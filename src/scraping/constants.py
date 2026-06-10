import re

USER_AGENT = "MyRAGBot/1.0 (+mailto:you@example.com)"
TIMEOUT = 20
DELAY_SECONDS = 0.1
MAX_PAGES = 100

# Explicit non-content tags to drop entirely (tag + all children)
NON_CONTENT_TAGS = {
    "script",
    "style",
    "noscript",
    "iframe",
    "canvas",
    "template",
    "meta",
}

# Common HTML presentation/styling attributes you may want to strip
PRESENTATION_ATTRS = {
    "style",
    "class",
    "align",
    "bgcolor",
    "border",
    "width",
    "height",
    "cellpadding",
    "cellspacing",
    "valign",
    "color",
}

CHROME_TAGS = {"nav", "header", "footer", "aside"}
CHROME_ROLES = {"navigation", "banner", "contentinfo", "menu", "menuitem", "search"}

NOISE_TEXT_PATTERNS = [
    re.compile(r"\bskip to (main content|navigation)\b", re.I),
    re.compile(r"\breport abuse\b", re.I),
    re.compile(r"\bcookie policy\b", re.I),
    re.compile(r"\bthis site uses cookies\b", re.I),
    re.compile(r"\baccept\b|\breject\b", re.I),  # keep if you want, but usually noise
]

SVG_TAGS = {"svg", "path", "g"}

# Common boilerplate/non-content regions to remove
BOILERPLATE_TAGS = {"header", "footer", "nav", "aside"}

# Roles commonly used for non-content UI
BOILERPLATE_ROLES = {
    "navigation", "banner", "contentinfo",
    "menu", "menuitem", "menubar",
    "search", "complementary",
}

# Class/id keyword heuristics (covers menus, breadcrumbs, cookie banners, ads, share panels, related posts, etc.)
BOILERPLATE_KEYWORDS = {
    # navigation + structure
    "nav", "navbar", "navigation", "menu", "submenu", "drawer", "sidebar", "aside",
    "breadcrumb", "breadcrumbs",
    "header", "footer", "masthead",
    # consent / cookie
    "cookie", "consent", "gdpr", "ccpa",
    # ads / tracking widgets
    "ad", "ads", "advert", "advertisement", "sponsor", "sponsored", "promo", "promotion",
    "doubleclick", "googlesyndication",
    # social sharing
    "share", "sharing", "social", "follow", "facebook", "twitter", "linkedin", "pinterest",
    # related / recommended
    "related", "recommend", "recommended", "you-may-also-like", "more-like-this",
    "popular", "trending",
    # popups/overlays
    "modal", "popup", "overlay", "banner",
}

# Regexes for quick text-based removal (cookie banners, share panels, etc.)
BOILERPLATE_TEXT_PATTERNS = [
    re.compile(r"\bthis site uses cookies\b", re.I),
    re.compile(r"\bwe use cookies\b", re.I),
    re.compile(r"\bcookie policy\b", re.I),
    re.compile(r"\baccept\b.*\bcookies\b", re.I),
    re.compile(r"\bshare (this|on)\b", re.I),
    re.compile(r"\bfollow us\b", re.I),
    re.compile(r"\brelated (posts|articles)\b", re.I),
    re.compile(r"\brecommended (for you)?\b", re.I),
    re.compile(r"\badvertisement\b", re.I),
]

# Google Sites text snippets that are almost always boilerplate
_GOOGLESITES_NOISE_TEXT = [
    re.compile(r"\bskip to main content\b", re.I),
    re.compile(r"\bskip to navigation\b", re.I),
    re.compile(r"\breport abuse\b", re.I),
    re.compile(r"\bpage details\b", re.I),
    re.compile(r"\bpage updated\b", re.I),
    re.compile(r"\bcookie policy\b", re.I),
    re.compile(r"\bthis site uses cookies from google\b", re.I),
    re.compile(r"\baccept\b|\breject\b", re.I),  # usually only appears in cookie banner region
    re.compile(r"\bsite actions\b", re.I),
    re.compile(r"\bopen search bar\b", re.I),
    re.compile(r"\bsearch this site\b", re.I),
    re.compile(r"\bembedded files\b", re.I),
]

# Google Sites structural IDs/classes that frequently map to chrome
_GOOGLESITES_ID_PREFIXES = (
    "atIdView",     # e.g., atIdViewHeader
    "docs-",        # e.g., docs-banner-container
    "HB1eCd-",      # banners / UI containers
)

# Google Sites chrome roles
_GOOGLESITES_ROLES = {
    "banner", "navigation", "contentinfo",
    "menu", "menuitem", "menubar",
    "search", "button",  # NOTE: we won't remove all buttons; only the known containers/selectors
}

# Regex helpers
_RE_WS = re.compile(r"\s+")
_RE_STYLE_DISPLAY_NONE = re.compile(r"display\s*:\s*none", re.I)
_RE_STYLE_VIS_HIDDEN = re.compile(r"visibility\s*:\s*hidden", re.I)
_RE_STYLE_OPACITY_ZERO = re.compile(r"opacity\s*:\s*0(\.0+)?\b", re.I)
_RE_STYLE_ZERO_SIZE = re.compile(
    r"(?:(?:width|height)\s*:\s*0(?:px|rem|em|%)?\b)|(?:max-(?:width|height)\s*:\s*0)",
    re.I,
)
_RE_STYLE_CLIP = re.compile(r"\bclip(?:-path)?\s*:\s*(?:rect|inset)\b", re.I)

DROP_QUERY_KEYS = {
    "utm_source","utm_medium","utm_campaign","utm_term","utm_content",
    "gclid","fbclid","mc_cid","mc_eid","ref","source"
}