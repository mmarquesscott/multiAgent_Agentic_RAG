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

ACRONYM_MAP = {
    "CPMS": "Central Portfolio Management System",
    "NIHR": "National Institute for Health and Care Research",
    "RDN": "Research Delivery Network",
    "HRA": "Health Research Authority",
    "DHSC": "Department of Health and Social Care",
    "IRAS": "Integrated Research Application System",
    "SOP": "Standard Operating Procedure",
    "SOECAT": "Schedule of Events Cost Attribution Tool",
    "ABPI": "Association of the British Pharmaceutical Industry",
    "ACAT": "Activity Capture and Attribution Template",
    "AcoRD": "Attributing the costs of health and social care Research and Development",
    "AHP": "Allied Health Professional",
    "API": "Associate Principle Investigator/ Application Programming Interface",
    "AMRC": "Association of Medical Research Charities",
    "APM": "Association for Project Management",
    "BAU": "Business-as-usual",
    "BCDR": "Business Continuity and Disaster Recovery",
    "BCR": "Business Change Request",
    "BD": "Business Development",
    "BDM": "Business Development and Marketing",
    "BI": "Business Intelligence",
    "BIU": "Business Intelligence Unit",
    "BPoR": "Be Part of Research",
    "BRC": "Biomedical Research Centre",
    "CC": "Coordinating Centre",
    "CD": "Clinical Director",
    "CDA": "Confidentiality Disclosure Agreement",
    "CCG": "Clinical Commissioning Group",
    "CP&P": "Corporate Planning and Programmes",
    "CEO": "Chief Executive Officer",
    "CI": "Continuous Improvement/ Chief Investigator",
    "CIO": "Chief Information Officer",
    "CO": "Corporate Operations",
    "COO": "Chief Operating Officer",
    "COTS": "Commercial off the Shelf systems",
    "CPMS": "Central Portfolio Management System",
    "CRM": "Customer Relationship Management",
    "CRN": "Clinical Research Network",
    "CRNCC": "Clinical Research Network Coordinating Centre",
    "CRO": "Contract Research Organisation",
    "CRSL": "Clinical Research Specialty Lead",
    "CRUK": "Cancer Research UK",
    "CSP": "Coordinated System for Gaining NHS permission",
    "DeNDRoN": "Dementia and Neurodegeneration",
    "DHSC": "Department of Health and Social Care",
    "DRD": "Divisonal Research Delivery",
    "ENRICH": "Enabling Research in Care Homes",
    "ETC": "Excess Treatment Costs",
    "FeAT": "Feasibility Assessment Tool",
    "FRF": "Find Recruit and Follow up",
    "FTE": "Full Time Equivalent",
    "GCP": "Good Clinical Practice",
    "GEL": "Genomics England Ltd",
    "GSTFT": "Guy’s and St Thomas’ NHS Foundation Trust",
    "HDRUK": "Health Data Research UK",
    "HEE": "Health Education England",
    "HEI": "Health Education Institute",
    "HLO": "High Level Objective",
    "HRA": "Health Research Authority",
    "HSCIC": "Health & Social Care Information Centre (now know as NHS Digital)",
    "I&K": "Information and Knowledge",
    "IAG": "Industry Application Gateway",
    "IAO": "Information Assest Owner",
    "ICL": "Imperial College London",
    "ICS": "Integrated Care System",
    "ICT": "Information and Communications Technology",
    "IDM": "Identity Management",
    "IG": "Information Governance",
    "IISP": "Institute of Information Security Professionals",
    "IoP": "Institute of Psychiatry",
    "IPR": "Intellectual Property Rights",
    "IRAS": "HRA Integrated Research Application System",
    "IS": "Information Systems",
    "KCL": "King’s College London",
    "KPI": "Key Performance Indicator",
    "LCRN": "Local Clinical Research Network",
    "LMS": "Learning Management System",
    "LPMS": "Local Portfolio Management System",
    "LPMS SoC": "LPMS Systems of Choice",
    "MDMD": "Milestones, Deliverables and Milestone Dates",
    "MOOC": "Massive Open Online Courses",
    "MRC": "Medical Research Council",
    "NCRN": "NIHR Cancer Research Network",
    "NETSCC": "NIHR Evaluation, Trials and Studies Coordinating Centre",
    "NHS": "National Health Service",
    "NIHR": "National Institute for Health Research",
    "NOCRI": "NIHR Office for Clinical Research Infrastructure",
    "NSG": "National Specialty Group",
    "NSL": "National Specialty Lead",
    "ODP": "Open Data Platform",
    "OLA": "Operational Level Agreement",
    "OoCIO": "Office of the Chief Information Officer",
    "P3M3": "Portfolio, Programme and Project Management Maturity Model",
    "PA": "PA Consulting",
    "PANORAMIC": "Anti-viral Platform Study: Platform Adaptive trial of NOvel antiviRals for eArly treatMent of COVID-19 In the Community",
    "PI": "Principle Investigator",
    "PID": "Project Initiation Document",
    "PMF": "Performance Management Framework",
    "PMO": "Programme Management Office",
    "PO": "Purchase order/ Product Owner",
    "POF": "Performance and Operating Framework",
    "PPI": "Patient and Public Involvement",
    "PPIE": "Patient and Public Involvement and Engagement",
    "PRIDES": "Primary Care Research Informatics & Digital Environment Solutions",
    "RAID": "Risk, Actions, Issues and Decisions (or Dependencies)",
    "RDD": "Research Delivery Directorate",
    "R&D": "Research and Development",
    "RAG": "Red Amber Green",
    "RFC": "Request For Change",
    "ROM": "Rough Order of Magnitute",
    "RSSL": "Regional Specialty or Setting Lead",
    "RTS": "Reference Terminology Service",
    "SDA": "Standards and Design Authority",
    "SLA": "Service Level Agreement",
    "SMT": "Senior Management Team",
    "SOA": "Service Oriented Architecture",
    "SOP": "Standard Operating Procedure",
    "SRDS": "Staff Review and Development Scheme",
    "SWG": "Strategy Working Group",
    "SWOT": "Strengths, Weaknesses, Opportunities, Threats",
    "TCC": "Trainees Coordinating Centre",
    "TOR": "Terms of Reference",
    "UCL": "University College London",
    "UKCRC": "UK Clinical Research Collaboration",
    "UKCRN": "UK Clinical Research Network",
    "UKCTG": "UK Clinical Trials Gateway",
    "UKTI": "UK Trade and Investment",
    "UoL": "University of Leeds",
    "UPH": "Urgent Public Health",
    "vBIU": "Virtual Business Intelligence Unit",
    "VFM": "Value for Money",
    "VSAM": "Vision, Strategy, Action, Metrics",
    "WLOD": "Workforce, Learning and Organisational Development",
    "WTE": "Whole Time Equivalent"
}


