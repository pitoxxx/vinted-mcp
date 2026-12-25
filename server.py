"""
Vinted MCP Server — Universal Custom Connector

Exposes Vinted's (unofficial) catalog API as MCP tools: search listings,
read item/seller details, browse a seller's closet, check seller feedback,
and look up catalog/filter IDs needed to narrow a search.

Built on the `vinted-api-wrapper` package (https://pypi.org/project/vinted-api-wrapper/),
which handles Vinted's cookie/anti-bot session for us via `cloudscraper`.

Transports:
    python server.py                        # stdio (local, for Claude Desktop / Claude Code)
    python server.py --http                 # streamable HTTP (remote, for any MCP client)
    python server.py --http --port 8000     # custom port
    python server.py --http --host 0.0.0.0  # bind to all interfaces

Environment variables (or .env file):
    VINTED_MCP_API_KEY       — Bearer token for HTTP auth (required in HTTP mode)
    VINTED_MCP_HOST          — Bind address (default: 0.0.0.0)
    VINTED_MCP_PORT          — Port number (default: 8000)
    VINTED_MCP_DEFAULT_DOMAIN — Default Vinted country domain (default: fr)
"""

from __future__ import annotations

import json
import os
import sys
import time
import logging
import secrets
import re
from urllib.parse import urlencode
from typing import Any, Dict, List, Optional

from bs4 import BeautifulSoup
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field
from mcp.server.fastmcp import FastMCP

from vinted import Vinted
from vinted.exceptions import RateLimitExceededException
from vinted_scraper._wrapper import VintedWrapper

# ---------------------------------------------------------------------------
# Load .env file (if present) before reading any env vars
# ---------------------------------------------------------------------------
load_dotenv()

# ---------------------------------------------------------------------------
# Configuration from environment
# ---------------------------------------------------------------------------
API_KEY = os.environ.get("VINTED_MCP_API_KEY", "")
DEFAULT_HOST = os.environ.get("VINTED_MCP_HOST", "127.0.0.1")
DEFAULT_PORT = int(os.environ.get("VINTED_MCP_PORT", "8000"))
DEFAULT_DOMAIN = os.environ.get("VINTED_MCP_DEFAULT_DOMAIN", "fr")
CORS_ORIGINS = [
    o.strip() for o in os.environ.get("VINTED_MCP_CORS_ORIGINS", "").split(",") if o.strip()
]

# Quiet down the wrapper's own verbose (DEBUG-level, stdout) logging so it
# doesn't clutter a stdio MCP transport (which uses stdout for protocol
# messages, not logs) or the tool output.
logging.getLogger("vinted").setLevel(logging.WARNING)
logging.getLogger("vinted.vinted").setLevel(logging.WARNING)

logger = logging.getLogger("vinted_mcp")

mcp = FastMCP("vinted_mcp")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DOMAINS = [
    "pl", "fr", "at", "be", "cz", "de", "dk", "es", "fi", "gr", "hr", "hu",
    "it", "lt", "lu", "nl", "pt", "ro", "se", "sk", "co.uk", "com",
]

SORT_OPTIONS = ["relevance", "price_high_to_low", "price_low_to_high", "newest_first"]

CLIENT_TTL_SECONDS = 15 * 60  # refresh cloudscraper session/cookies periodically

# ---------------------------------------------------------------------------
# Client management
# ---------------------------------------------------------------------------

_clients: Dict[str, tuple[Vinted, float]] = {}
_wrappers: Dict[str, tuple[VintedWrapper, float]] = {}


def _validate_domain(domain: str) -> str:
    d = (domain or DEFAULT_DOMAIN).strip().lower()
    if d not in DOMAINS:
        raise ValueError(f"Unsupported Vinted domain '{domain}'. Allowed: {', '.join(DOMAINS)}")
    return d


def _validate_order(order: str) -> str:
    o = (order or "newest_first").strip().lower()
    if o not in SORT_OPTIONS:
        raise ValueError(f"Unsupported sort order '{order}'. Allowed: {', '.join(SORT_OPTIONS)}")
    return o


def _get_client(domain: str) -> Vinted:
    """Return a cached Vinted client for this domain, refreshing it if stale."""
    domain = _validate_domain(domain)
    now = time.time()
    cached = _clients.get(domain)
    if cached and (now - cached[1]) < CLIENT_TTL_SECONDS:
        return cached[0]
    client = Vinted(domain=domain)
    _clients[domain] = (client, now)
    return client


def _get_wrapper(domain: str) -> VintedWrapper:
    """Return a cached VintedWrapper for this domain, refreshing it if stale."""
    domain = _validate_domain(domain)
    now = time.time()
    cached = _wrappers.get(domain)
    if cached and (now - cached[1]) < CLIENT_TTL_SECONDS:
        return cached[0]
    wrapper = VintedWrapper(f"https://www.vinted.{domain}")
    _wrappers[domain] = (wrapper, now)
    return wrapper


def _handle_error(e: Exception, context: str) -> str:
    """Consistent, actionable error formatting across all tools."""
    if isinstance(e, RateLimitExceededException):
        return (
            "Error: Vinted rate-limited this session (HTTP 429). "
            "Wait a bit before retrying, and avoid firing requests back to back."
        )
    status = getattr(getattr(e, "response", None), "status_code", None)
    if status == 404:
        return f"Error: not found while {context} (HTTP 404). Double-check the ID."
    if status in (401, 403):
        return (
            f"Error: Vinted's anti-bot protection rejected the request while {context} "
            f"(HTTP {status}). A fresh session/cookie is fetched automatically on retry, which "
            "resolves this if it was transient — but a *consistent* 403 usually means Vinted is "
            "fingerprinting/blocking the network this server runs on (common for cloud/datacenter "
            "IPs) rather than anything wrong with the request itself. If it persists from your own "
            "machine too, it likely needs a residential proxy or a real-browser-based approach "
            "instead of plain HTTP requests."
        )
    if status is not None:
        return f"Error: Vinted API request failed while {context} (HTTP {status})."
    return f"Error: unexpected error while {context}: {type(e).__name__}: {e}"


# ---------------------------------------------------------------------------
# Formatting helpers — trim Vinted's verbose dataclasses down to what's
# actually useful to an agent browsing listings, to keep tool output compact.
# ---------------------------------------------------------------------------


def _price(p: Any) -> Optional[str]:
    if p is None:
        return None
    if isinstance(p, str):
        return p
    amount = getattr(p, "amount", None)
    currency = getattr(p, "currency_code", None)
    if amount is not None and currency:
        return f"{amount} {currency}"
    return str(p)


def _format_item(item: Any) -> Dict[str, Any]:
    return {
        "id": item.id,
        "title": item.title,
        "price": _price(item.price),
        "total_price": _price(item.total_item_price),
        "brand": item.brand_title,
        "size": item.size_title,
        "status": item.status,
        "favourites": item.favourite_count,
        "views": item.view_count,
        "promoted": item.promoted,
        "seller": getattr(item.user, "login", None),
        "seller_id": getattr(item.user, "id", None),
        "photo_url": getattr(item.photo, "url", None),
        "url": item.url,
    }


def _format_detailed_item(item: Any) -> Dict[str, Any]:
    return {
        "id": item.id,
        "title": item.title,
        "description": item.description,
        "price": item.price,
        "total_price": item.total_item_price,
        "service_fee": item.service_fee,
        "currency": item.currency,
        "status": item.status,
        "brand": getattr(item.brand_dto, "title", None) if item.brand_dto else None,
        "seller": getattr(item.user, "login", None),
        "seller_id": getattr(item.user, "id", None),
        "seller_feedback_reputation": getattr(item.user, "feedback_reputation", None),
        "seller_feedback_count": getattr(item.user, "feedback_count", None),
        "favourites": item.favourite_count,
        "views": item.view_count,
        "is_reserved": item.is_reserved,
        "is_closed": item.is_closed,
        "can_buy": item.can_buy,
        "photos": [p.full_size_url for p in (item.photos or []) if p.full_size_url],
        "url": item.url,
    }


def _format_user(user: Any) -> Dict[str, Any]:
    return {
        "id": user.id,
        "login": user.login,
        "business": user.business,
        "city": user.city,
        "country": user.country_title,
        "item_count": user.item_count,
        "followers_count": user.followers_count,
        "following_count": user.following_count,
        "positive_feedback_count": user.positive_feedback_count,
        "neutral_feedback_count": user.neutral_feedback_count,
        "negative_feedback_count": user.negative_feedback_count,
        "feedback_reputation": user.feedback_reputation,
        "feedback_count": user.feedback_count,
        "is_on_holiday": user.is_on_holiday,
        "about": user.about,
        "profile_url": user.profile_url,
    }


def _format_catalog(cat: Any, depth: int = 0, max_depth: int = 3) -> Dict[str, Any]:
    out = {
        "id": cat.id,
        "title": cat.title,
        "code": cat.code,
        "item_count": cat.item_count,
    }
    if cat.catalogs and depth < max_depth:
        out["subcategories"] = [_format_catalog(c, depth + 1, max_depth) for c in cat.catalogs]
    return out


def _format_filter_option(opt: Any, depth: int = 0, max_depth: int = 2) -> Dict[str, Any]:
    out = {"id": opt.id, "title": opt.title}
    if opt.options and depth < max_depth:
        out["options"] = [_format_filter_option(o, depth + 1, max_depth) for o in opt.options[:200]]
    return out


def _format_filter(f: Any) -> Dict[str, Any]:
    return {
        "id": f.id,
        "code": f.code,
        "title": f.title,
        "selection_type": f.selection_type,
        "option_count": len(f.options),
        "options": [_format_filter_option(o) for o in f.options[:100]],
    }


# ---------------------------------------------------------------------------
# Input models
# ---------------------------------------------------------------------------


class SearchItemsInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    query: Optional[str] = Field(
        default=None, description="Keyword search text, e.g. 'nike air max' or 'robe bohème'."
    )
    domain: str = Field(
        default=DEFAULT_DOMAIN,
        description=f"Vinted country domain to search. One of: {', '.join(DOMAINS)}.",
    )
    order: str = Field(
        default="newest_first",
        description=f"Sort order. One of: {', '.join(SORT_OPTIONS)}.",
    )
    price_from: Optional[float] = Field(default=None, description="Minimum price filter.", ge=0)
    price_to: Optional[float] = Field(default=None, description="Maximum price filter.", ge=0)
    catalog_ids: Optional[List[int]] = Field(
        default=None,
        description="Category IDs to filter by (use vinted_list_catalogs to look these up).",
    )
    brand_ids: Optional[List[int]] = Field(
        default=None,
        description="Brand IDs to filter by (use vinted_catalog_filters to look these up).",
    )
    size_ids: Optional[List[int]] = Field(default=None, description="Size IDs to filter by.")
    status_ids: Optional[List[int]] = Field(
        default=None, description="Condition/status IDs to filter by (e.g. new with tags, good)."
    )
    color_ids: Optional[List[int]] = Field(default=None, description="Color IDs to filter by.")
    page: int = Field(default=1, ge=1, description="Page number, 1-indexed.")
    per_page: int = Field(default=20, ge=1, le=96, description="Results per page (max 96).")


class ItemIdInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    item_id: int = Field(..., description="Numeric Vinted item ID (from a search result's 'id' field).")
    domain: str = Field(default=DEFAULT_DOMAIN, description=f"Vinted domain. One of: {', '.join(DOMAINS)}.")


class UserIdInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    user_id: int = Field(..., description="Numeric Vinted user/seller ID.")
    domain: str = Field(default=DEFAULT_DOMAIN, description=f"Vinted domain. One of: {', '.join(DOMAINS)}.")


class UserItemsInput(UserIdInput):
    page: int = Field(default=1, ge=1, description="Page number, 1-indexed.")
    per_page: int = Field(default=20, ge=1, le=96, description="Results per page (max 96).")
    order: str = Field(default="newest_first", description=f"Sort order. One of: {', '.join(SORT_OPTIONS)}.")


class UserFeedbacksInput(UserIdInput):
    page: int = Field(default=1, ge=1, description="Page number, 1-indexed.")
    per_page: int = Field(default=20, ge=1, le=100, description="Results per page.")


class SearchUsersInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    query: str = Field(..., min_length=1, description="Username or keyword to search for.")
    domain: str = Field(default=DEFAULT_DOMAIN, description=f"Vinted domain. One of: {', '.join(DOMAINS)}.")
    page: int = Field(default=1, ge=1, description="Page number, 1-indexed.")
    per_page: int = Field(default=20, ge=1, le=100, description="Results per page.")


class ListCatalogsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    domain: str = Field(default=DEFAULT_DOMAIN, description=f"Vinted domain. One of: {', '.join(DOMAINS)}.")


class CatalogFiltersInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    domain: str = Field(default=DEFAULT_DOMAIN, description=f"Vinted domain. One of: {', '.join(DOMAINS)}.")
    query: Optional[str] = Field(default=None, description="Keyword to scope the filters to, e.g. 'sneakers'.")
    catalog_ids: Optional[List[int]] = Field(
        default=None, description="Category ID(s) to scope the filters to (from vinted_list_catalogs)."
    )


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


def _search_via_web_catalog(params: SearchItemsInput) -> Dict[str, Any]:
    """Fallback search by scraping Vinted's server-rendered web catalog.

    Used when Vinted's private REST API endpoint (/api/v2/catalog/items) returns
    404 (due to Vinted deprecating the legacy endpoint).
    """
    domain = _validate_domain(params.domain)
    base_url = f"https://www.vinted.{domain}/catalog"
    query_params: Dict[str, Any] = {}
    if params.query:
        query_params["search_text"] = params.query
    if params.order:
        query_params["order"] = _validate_order(params.order)
    if params.price_from is not None:
        query_params["price_from"] = params.price_from
    if params.price_to is not None:
        query_params["price_to"] = params.price_to
    if params.page and params.page > 1:
        query_params["page"] = params.page

    encoded_pairs = []
    for k, v in query_params.items():
        encoded_pairs.append((k, str(v)))

    for cat_id in (params.catalog_ids or []):
        encoded_pairs.append(("catalog_ids[]", str(cat_id)))
    for b_id in (params.brand_ids or []):
        encoded_pairs.append(("brand_ids[]", str(b_id)))
    for s_id in (params.size_ids or []):
        encoded_pairs.append(("size_ids[]", str(s_id)))
    for st_id in (params.status_ids or []):
        encoded_pairs.append(("status_ids[]", str(st_id)))
    for c_id in (params.color_ids or []):
        encoded_pairs.append(("color_ids[]", str(c_id)))

    url = f"{base_url}?{urlencode(encoded_pairs)}" if encoded_pairs else base_url

    try:
        wrapper = _get_wrapper(domain)
        headers = wrapper._build_page_headers()
        response = wrapper._client.get(url, headers=headers)
        if response.status_code in (401, 403):
            wrapper.refresh_session()
            headers = wrapper._build_page_headers()
            response = wrapper._client.get(url, headers=headers)
    except Exception:
        client = _get_client(domain)
        response = client.scraper.get(
            url,
            headers=client.headers,
            cookies=client.cookies,
            proxies=client.proxy,
        )

    if response.status_code == 403:
        raise PermissionError(
            "Vinted anti-bot protection triggered (HTTP 403). "
            "Please wait a moment before retrying."
        )
    if response.status_code != 200:
        response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")
    links = soup.find_all("a", href=re.compile(r"/items/\d+"))
    seen_ids = set()
    items: List[Dict[str, Any]] = []

    for a in links:
        href = a.get("href", "")
        title_attr = a.get("title", "")
        m = re.search(r"/items/(\d+)", href)
        if not m:
            continue
        item_id = int(m.group(1))
        if item_id in seen_ids or not title_attr:
            continue
        seen_ids.add(item_id)

        brand_m = re.search(r"(?:Marque|Brand|Marca|Marke|Marka):\s*([^,]+)", title_attr, re.I)
        etat_m = re.search(r"(?:État|Condition|Stato|Estado|Zustand|Stan):\s*([^,]+)", title_attr, re.I)
        taille_m = re.search(r"(?:Taille|Size|Taglia|Talla|Größe|Rozmiar):\s*([^,]+)", title_attr, re.I)
        first_label_m = re.search(
            r",\s*(?:Marque|Brand|Marca|Marke|Marka|État|Condition|Stato|Estado|Zustand|Stan):",
            title_attr,
            re.I,
        )
        title = title_attr[:first_label_m.start()].strip() if first_label_m else title_attr
        prices = re.findall(r"(\d+(?:[.,]\d+)?\s*(?:€|\$|£|PLN|CHF|SEK|DKK))", title_attr)

        img = a.find("img") or soup.find("img", attrs={"data-testid": f"product-item-id-{item_id}--image--img"})
        photo_url = img.get("src") if img else None
        clean_url = f"https://www.vinted.{domain}{href.split('?')[0]}"

        items.append({
            "id": item_id,
            "title": title,
            "price": prices[0] if prices else None,
            "total_price": prices[1] if len(prices) > 1 else (prices[0] if prices else None),
            "brand": brand_m.group(1).strip() if brand_m else None,
            "size": taille_m.group(1).strip() if taille_m else None,
            "status": etat_m.group(1).strip() if etat_m else None,
            "favourites": None,
            "views": None,
            "promoted": False,
            "seller": None,
            "seller_id": None,
            "photo_url": photo_url,
            "url": clean_url,
        })

        if len(items) >= params.per_page:
            break

    return {
        "total_entries": len(items),
        "total_pages": 1,
        "page": params.page,
        "items": items,
    }


@mcp.tool(
    name="vinted_search_items",
    annotations={
        "title": "Search Vinted listings",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True,
    },
)
def vinted_search_items(params: SearchItemsInput) -> str:
    """Search Vinted's live catalog by keyword and/or filters.

    Use vinted_list_catalogs and vinted_catalog_filters first if you need
    category/brand/size/color/status IDs to narrow the search.

    Returns JSON: {"total_entries", "total_pages", "page", "items": [...]},
    where each item has id, title, price, total_price, brand, size, status,
    favourites, views, seller, seller_id, photo_url, url.
    """
    try:
        data = _search_via_web_catalog(params)
        return json.dumps(data, indent=2, ensure_ascii=False)
    except Exception as e:  # noqa: BLE001 — surfaced to the agent as a tool error
        return _handle_error(e, "searching items")


@mcp.tool(
    name="vinted_get_item",
    annotations={
        "title": "Get Vinted item details",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True,
    },
)
def vinted_get_item(params: ItemIdInput) -> str:
    """Fetch full details for a single Vinted item by its numeric ID.

    Returns JSON with title, description, price, currency, status, brand,
    seller info (login, feedback reputation/count), favourites, views,
    reservation/closed state, purchasability, photo URLs, and the item URL.
    """
    try:
        client = _get_client(params.domain)
        result = client.item_info(params.item_id)
        return json.dumps(_format_detailed_item(result.item), indent=2, ensure_ascii=False)
    except Exception as e:  # noqa: BLE001
        return _handle_error(e, f"fetching item {params.item_id}")


@mcp.tool(
    name="vinted_get_user",
    annotations={
        "title": "Get Vinted seller/user profile",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True,
    },
)
def vinted_get_user(params: UserIdInput) -> str:
    """Fetch a Vinted user's public profile, including feedback/reputation stats.

    Returns JSON with login, business flag, city/country, item count,
    followers/following, positive/neutral/negative feedback counts,
    feedback reputation (0-1 float), and profile URL.
    """
    try:
        client = _get_client(params.domain)
        result = client.user_info(params.user_id)
        return json.dumps(_format_user(result.user), indent=2, ensure_ascii=False)
    except Exception as e:  # noqa: BLE001
        return _handle_error(e, f"fetching user {params.user_id}")


@mcp.tool(
    name="vinted_get_user_items",
    annotations={
        "title": "Browse a seller's closet",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True,
    },
)
def vinted_get_user_items(params: UserItemsInput) -> str:
    """List everything a specific Vinted seller currently has for sale.

    Returns JSON: {"items": [...]} using the same compact item shape as
    vinted_search_items.
    """
    try:
        client = _get_client(params.domain)
        result = client.user_items(
            params.user_id, page=params.page, per_page=params.per_page, order=params.order
        )
        items = result.items or []
        return json.dumps({"items": [_format_item(i) for i in items]}, indent=2, ensure_ascii=False)
    except Exception as e:  # noqa: BLE001
        return _handle_error(e, f"fetching items for user {params.user_id}")


@mcp.tool(
    name="vinted_get_user_feedbacks",
    annotations={
        "title": "Get a seller's buyer reviews",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True,
    },
)
def vinted_get_user_feedbacks(params: UserFeedbacksInput) -> str:
    """Fetch individual buyer/seller feedback comments for a Vinted user.

    Useful for judging whether a seller is trustworthy before buying.
    Returns JSON: {"feedbacks": [{"rating", "feedback", "item_title",
    "created_at", "from_user"}]}.
    """
    try:
        client = _get_client(params.domain)
        result = client.user_feedbacks(params.user_id, page=params.page, per_page=params.per_page)
        feedbacks = [
            {
                "rating": f.rating,
                "feedback": f.feedback,
                "item_title": f.item_title,
                "created_at": f.created_at,
                "from_user": getattr(f.user, "login", None),
            }
            for f in result.user_feedbacks
        ]
        return json.dumps({"feedbacks": feedbacks}, indent=2, ensure_ascii=False)
    except Exception as e:  # noqa: BLE001
        return _handle_error(e, f"fetching feedback for user {params.user_id}")


@mcp.tool(
    name="vinted_search_users",
    annotations={
        "title": "Search Vinted users",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True,
    },
)
def vinted_search_users(params: SearchUsersInput) -> str:
    """Search Vinted for users/sellers by username or keyword.

    Returns JSON: {"users": [{"id", "login", "item_count", "feedback_reputation", ...}]}.
    """
    try:
        client = _get_client(params.domain)
        result = client.search_users(params.query, page=params.page, per_page=params.per_page)
        return json.dumps(
            {"users": [_format_user(u) for u in result.users]}, indent=2, ensure_ascii=False
        )
    except Exception as e:  # noqa: BLE001
        return _handle_error(e, "searching users")


@mcp.tool(
    name="vinted_list_catalogs",
    annotations={
        "title": "List Vinted categories",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True,
    },
)
def vinted_list_catalogs(params: ListCatalogsInput) -> str:
    """List Vinted's full category tree (e.g. Women > Shoes > Sneakers), with IDs.

    Use the returned 'id' values as 'catalog_ids' in vinted_search_items to
    scope a search to a category. Nested up to 3 levels deep.

    Returns JSON: {"catalogs": [{"id", "title", "code", "item_count", "subcategories": [...]}]}.
    """
    try:
        client = _get_client(params.domain)
        catalogs = client.catalogs_list()
        return json.dumps({"catalogs": [_format_catalog(c) for c in catalogs]}, indent=2, ensure_ascii=False)
    except Exception as e:  # noqa: BLE001
        return _handle_error(e, "listing catalogs")


@mcp.tool(
    name="vinted_catalog_filters",
    annotations={
        "title": "Get available search filters (brands, sizes, colors, conditions)",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True,
    },
)
def vinted_catalog_filters(params: CatalogFiltersInput) -> str:
    """Look up the filter options (brand/size/color/status IDs, etc.) available
    for a given keyword and/or category, to use with vinted_search_items.

    Large option lists (e.g. brands) are capped at 100 top-level entries;
    narrow with 'query' or 'catalog_ids' to see more specific results.

    Returns JSON: {"filters": [{"code", "title", "option_count", "options": [...]}]}.
    """
    try:
        client = _get_client(params.domain)
        result = client.catalog_filters(query=params.query, catalog_ids=params.catalog_ids)
        return json.dumps(
            {"filters": [_format_filter(f) for f in result.filters]}, indent=2, ensure_ascii=False
        )
    except Exception as e:  # noqa: BLE001
        return _handle_error(e, "fetching catalog filters")


# ---------------------------------------------------------------------------
# HTTP app factory — wraps the MCP ASGI app with auth + health check + CORS
# ---------------------------------------------------------------------------


def _build_http_app(api_key: str):
    """
    Create a Starlette ASGI app that:
      1. Serves GET /health without auth (for uptime monitors / load balancers)
      2. Validates Bearer token on all other requests
      3. Adds CORS headers for web-based MCP clients
      4. Delegates MCP protocol handling to FastMCP's streamable HTTP app
    """
    from starlette.applications import Starlette
    from starlette.middleware import Middleware
    from starlette.middleware.cors import CORSMiddleware
    from starlette.requests import Request
    from starlette.responses import JSONResponse
    from starlette.routing import Route, Mount

    # Get the underlying MCP ASGI app
    mcp_app = mcp.streamable_http_app()

    # --- Health check (no auth) ---
    async def health(request: Request):
        return JSONResponse({
            "status": "ok",
            "server": "vinted_mcp",
            "tools": 8,
            "transport": "streamable_http",
        })

    # --- Auth middleware ---
    async def auth_middleware(request: Request, call_next):
        # Skip auth for health check
        if request.url.path == "/health":
            return await call_next(request)

        # Validate bearer token
        auth_header = request.headers.get("authorization", "")
        if not auth_header.startswith("Bearer "):
            return JSONResponse(
                {"error": "Missing or invalid Authorization header. Use: Bearer <your-api-key>"},
                status_code=401,
            )
        token = auth_header[7:]  # len("Bearer ") == 7
        if not secrets.compare_digest(token, api_key):
            return JSONResponse(
                {"error": "Invalid API key."},
                status_code=401,
            )
        return await call_next(request)

    from starlette.middleware.base import BaseHTTPMiddleware

    class AuthMiddleware(BaseHTTPMiddleware):
        async def dispatch(self, request, call_next):
            return await auth_middleware(request, call_next)

    if not api_key:
        raise ValueError("API key is required in HTTP mode.")

    # --- Compose the app ---
    middleware = []
    if CORS_ORIGINS:
        middleware.append(
            Middleware(
                CORSMiddleware,
                allow_origins=CORS_ORIGINS,
                allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
                allow_headers=["*"],
            )
        )
    middleware.append(Middleware(AuthMiddleware))

    app = Starlette(
        routes=[
            Route("/health", health, methods=["GET"]),
            Mount("/", app=mcp_app),
        ],
        middleware=middleware,
    )

    return app


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def _parse_args():
    """Simple CLI argument parser (no external deps needed)."""
    args = {
        "http": "--http" in sys.argv,
        "host": DEFAULT_HOST,
        "port": DEFAULT_PORT,
    }
    if "--host" in sys.argv:
        args["host"] = sys.argv[sys.argv.index("--host") + 1]
    if "--port" in sys.argv:
        args["port"] = int(sys.argv[sys.argv.index("--port") + 1])
    return args


if __name__ == "__main__":
    args = _parse_args()

    if args["http"]:
        # --- HTTP mode: streamable HTTP with auth, CORS, health check ---
        import uvicorn

        host = args["host"]
        port = args["port"]

        if not API_KEY:
            # Auto-generate a key so the server is never accidentally open
            API_KEY_GENERATED = secrets.token_urlsafe(32)
            os.environ["VINTED_MCP_API_KEY"] = API_KEY_GENERATED
            logger.warning(
                "\n"
                "╔══════════════════════════════════════════════════════════════╗\n"
                "║  No VINTED_MCP_API_KEY set — generated a temporary one:     ║\n"
                "║                                                              ║\n"
                "║  %s  ║\n"
                "║                                                              ║\n"
                "║  Set VINTED_MCP_API_KEY in .env or your environment to       ║\n"
                "║  use a persistent key.                                       ║\n"
                "╚══════════════════════════════════════════════════════════════╝\n",
                API_KEY_GENERATED,
            )
            effective_key = API_KEY_GENERATED
        else:
            effective_key = API_KEY

        app = _build_http_app(effective_key)

        print(f"\n🚀 Vinted MCP server starting on http://{host}:{port}")
        print(f"   Health check: http://{host}:{port}/health")
        print(f"   MCP endpoint: http://{host}:{port}/mcp")
        if effective_key:
            print(f"   Auth: Bearer token required (VINTED_MCP_API_KEY)")
        print(f"   Default domain: vinted.{DEFAULT_DOMAIN}")
        print()

        uvicorn.run(app, host=host, port=port, log_level="info")
    else:
        # --- stdio mode: for Claude Desktop / Claude Code / local use ---
        mcp.run()  # stdio transport
