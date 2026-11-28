from bs4 import BeautifulSoup, Tag, Comment
from urllib.parse import urljoin
import re
import hashlib


from src.scraping.constants import (
    NON_CONTENT_TAGS,
    PRESENTATION_ATTRS,
    CHROME_TAGS,
    CHROME_ROLES,
    NOISE_TEXT_PATTERNS,
    SVG_TAGS,
    BOILERPLATE_TAGS,
    BOILERPLATE_ROLES,
    BOILERPLATE_KEYWORDS,
    BOILERPLATE_TEXT_PATTERNS,
    _GOOGLESITES_NOISE_TEXT,
    _GOOGLESITES_ID_PREFIXES,
    _GOOGLESITES_ROLES,
    _RE_WS,
    _RE_STYLE_DISPLAY_NONE,
    _RE_STYLE_VIS_HIDDEN,
    _RE_STYLE_OPACITY_ZERO,
    _RE_STYLE_ZERO_SIZE,
    _RE_STYLE_CLIP,
)


class HTMLCleaner:

    def remove_boilerplate_regions_google_sites(
        self,
        root: Tag,
        *,
        keep_main: bool = True,
        max_removals: int = 300,
    ) -> Tag:
        """
        Google Sites–optimized boilerplate remover.

        Removes:
        - top header/nav chrome (duplicated nav menus)
        - docs banner containers
        - site actions/report abuse/page details/page updated
        - cookie consent banner
        - search bar chrome + skip links
        - embedded-files UI blocks

        Protects:
        - anything that is (or contains) role="main" when keep_main=True

        Mutates DOM in-place.
        """
        if root is None or not isinstance(root, Tag):
            raise TypeError("root must be a BeautifulSoup Tag")
        

    def _tokens_from_attr(self, val) -> set[str]:
        """
        Turn class/id/aria-label values into searchable lowercase tokens.
        Handles strings, lists (class), etc.
        """
        if val is None:
            return set()
        if isinstance(val, (list, tuple)):
            s = " ".join(str(x) for x in val)
        else:
            s = str(val)
        s = s.replace("_", " ").replace("-", " ")
        return {t.lower() for t in re.findall(r"[a-zA-Z0-9]+", s)}

    def _looks_boilerplate_by_attrs(self, el: Tag) -> bool:
        """
        Heuristic: element likely boilerplate if class/id/aria-label mentions common UI regions.
        """
        toks = set()
        toks |= self._tokens_from_attr(el.attrs.get("id"))
        toks |= self._tokens_from_attr(el.attrs.get("class"))
        toks |= self._tokens_from_attr(el.attrs.get("aria-label"))
        toks |= self._tokens_from_attr(el.attrs.get("data-testid"))
        toks |= self._tokens_from_attr(el.attrs.get("role"))

        # Keyword match
        if toks & BOILERPLATE_KEYWORDS:
            return True

        # Common microdata-ish attributes sometimes used for breadcrumbs, etc.
        itemtype = str(el.attrs.get("itemtype") or "").lower()
        if "breadcrumb" in itemtype:
            return True

        return False


    def _looks_boilerplate_by_text(self, el: Tag, max_len: int = 280) -> bool:
        """
        Heuristic: short blocks matching cookie/share/related/ads text patterns.
        """
        txt = " ".join(el.get_text(" ", strip=True).split())
        if not txt or len(txt) > max_len:
            return False
        return any(rx.search(txt) for rx in BOILERPLATE_TEXT_PATTERNS)



    def remove_boilerplate_regions(
        self,
        root: Tag,
        *,
        keep_main: bool = True,
        max_removals: int = 200,
    ) -> Tag:
        """
        Remove boilerplate page regions / common non-content UI sections:
        - header/footer/nav/aside
        - menus, breadcrumbs
        - cookie banners
        - related posts/recommended blocks
        - ads/sponsored/promotional regions
        - social share/follow panels

        Uses a mix of:
        1) tag-based removal (header/footer/nav/aside)
        2) ARIA role-based removal
        3) class/id/aria-label keyword heuristics
        4) short text-pattern heuristics

        Notes:
        - Heuristic-based; without computed CSS we can’t be perfect.
        - `keep_main=True` avoids removing anything that contains role="main".

        Args:
            root: BeautifulSoup Tag (e.g., soup.body or soup.html)
            keep_main: if True, do not remove elements that (or whose descendants) contain role="main"
            max_removals: safety cap to avoid accidental over-removal

        Returns:
            root (mutated in-place)
        """
        if root is None or not isinstance(root, Tag):
            raise TypeError("root must be a BeautifulSoup Tag")

        def contains_main(tag: Tag) -> bool:
            if not keep_main:
                return False
            if tag.attrs and str(tag.attrs.get("role", "")).strip().lower() == "main":
                return True
            return bool(tag.find(attrs={"role": "main"}))

        removals = 0

        # 1) Remove by tag name (materialize lists before decomposing)
        for t in BOILERPLATE_TAGS:
            for el in list(root.find_all(t)):
                if removals >= max_removals:
                    return root
                if contains_main(el):
                    continue
                el.decompose()
                removals += 1

        # 2) Remove by ARIA role
        for el in list(root.find_all(attrs={"role": True})):
            if removals >= max_removals:
                return root
            if not isinstance(el, Tag) or not getattr(el, "attrs", None):
                continue
            if contains_main(el):
                continue

            role_val = el.attrs.get("role")
            roles = {str(role_val).strip().lower()} if not isinstance(role_val, (list, tuple)) else {
                str(r).strip().lower() for r in role_val
            }
            if roles & BOILERPLATE_ROLES:
                el.decompose()
                removals += 1

        # 3) Remove by attribute keyword heuristics (class/id/aria-label)
        # Iterate over a snapshot because we’ll decompose in-loop.
        for el in list(root.find_all(True)):
            if removals >= max_removals:
                return root
            if not isinstance(el, Tag) or not getattr(el, "attrs", None):
                continue
            if contains_main(el):
                continue
            if self._looks_boilerplate_by_attrs(el):
                # Be a bit conservative: avoid deleting large text blocks unless it’s clearly boilerplate
                txt = " ".join(el.get_text(" ", strip=True).split())
                if len(txt) < 800:
                    el.decompose()
                    removals += 1

        # 4) Remove by short text patterns (cookie banners, share panels, etc.)
        for el in list(root.find_all(True)):
            if removals >= max_removals:
                return root
            if not isinstance(el, Tag) or not getattr(el, "attrs", None):
                continue
            if contains_main(el):
                continue
            if self._looks_boilerplate_by_text(el):
                el.decompose()
                removals += 1

        return root    

    def remove_html_comments(self, root: Tag) -> Tag:
        """
        Remove all HTML comment nodes from a DOM subtree.

        This deletes things like:
            <!-- developer note -->
            <!-- disabled markup -->
            <!-- tracking / analytics -->

        Args:
            root: BeautifulSoup Tag (e.g. soup.html or soup.body)

        Returns:
            The same root Tag (mutated in-place).
        """
        if root is None or not isinstance(root, Tag):
            raise TypeError("root must be a BeautifulSoup Tag")

        # IMPORTANT:
        # Convert to list first so we don't mutate while iterating
#        comments = list(root.find_all(string=lambda t: isinstance(t, Comment)))

 #       for c in comments:
 #           # Parent may already be decomposed by earlier cleaners
 #           if getattr(c, "parent", None) is not None:
 #               c.extract()

        return root
    
    def _style_has_hidden_signals(self, style: str) -> bool:
        style = style or ""

        return any(
            rx.search(style)
            for rx in (
                _RE_STYLE_DISPLAY_NONE,
                _RE_STYLE_VIS_HIDDEN,
                _RE_STYLE_OPACITY_ZERO,
                _RE_STYLE_ZERO_SIZE,
                _RE_STYLE_CLIP,
            )
        )

    def _norm(self, s: str) -> str:
        return _RE_WS.sub(" ", (s or "").strip())

    def _is_offscreen(self, style: str) -> bool:
        """
        Heuristic: positioned far off-screen or translated far away.
        """
        style = (style or "").lower()

        if "position" not in style:
            return False

        if re.search(r"(left|top)\s*:\s*-\s*\d{3,}", style):
            return True

        if re.search(r"(right|bottom)\s*:\s*-\s*\d{3,}", style):
            return True

        if re.search(r"translate[xy]?\s*\(\s*-\s*\d{3,}", style):
            return True

        return False
    
    def _has_zero_sized_attrs(self, tag: Tag) -> bool:
        """
        Heuristic: explicit size attributes indicating effectively hidden.
        """
        for k in ("width", "height"):
            v = tag.attrs.get(k)
            if v is None:
                continue
            try:
                # values like "0", "0px"
                num = float(re.sub(r"[^0-9.\-]", "", str(v)) or "0")
                if num == 0:
                    return True
            except Exception:
                continue
        return False

    def _looks_like_duplicate_nav(self, tag: Tag, max_text_len: int = 240) -> bool:
        """
        Heuristic: blocks that are mostly links and look like menu/nav duplication.
        Useful for 'hidden menu' text or duplicate navigation containers.
        """
        txt = self._norm(tag.get_text(" ", strip=True))
        if not txt or len(txt) > max_text_len:
            return False

        links = tag.find_all("a")
        if not links:
            return False

        link_text = self._norm(" ".join(a.get_text(" ", strip=True) for a in links))
        if not link_text:
            return True

        # Link density: most of the text comes from links
        if len(link_text) / max(1, len(txt)) > 0.75 and len(links) >= 4:
            return True

        # Common nav tokens
        nav_tokens = {"home", "about", "contact", "privacy", "terms", "accessibility", "search"}
        tokens = set(t.lower() for t in re.findall(r"[a-zA-Z]+", txt))
        if len(tokens & nav_tokens) >= 2 and len(links) >= 3:
            return True

        return False    

    def remove_hidden_or_nonvisible_content(
        self,
        root: Tag,
        *,
        drop_duplicate_nav: bool = True,
        keep_main: bool = True,
        max_nav_removals: int = 10,
    ) -> Tag:
        """
        Detect and remove hidden / non-visible content from a DOM subtree.

        Removes elements when:
        - inline style includes display:none, visibility:hidden, opacity:0, zero size, clip/clip-path
        - has 'hidden' attribute
        - aria-hidden="true"
        - zero-size via width/height attrs
        - positioned far off-screen (heuristic)
        - collapsed accordions / disclosures (heuristic)
        - optionally: duplicate navigation/menu-like blocks (heuristic)

        Notes:
        - This is heuristic-based. It’s safer than nothing, but not perfect without computed CSS.
        - For RAG, this is typically beneficial because hidden menus and duplicate nav pollute chunks.

        Args:
            root: BeautifulSoup Tag (e.g., soup.body or soup.html)
            drop_duplicate_nav: remove blocks that look like menu/nav duplicates
            keep_main: if True, do not remove the element if it (or descendants) contains role="main"
            max_nav_removals: safety cap to avoid over-deleting if heuristics misfire

        Returns:
            root (mutated in-place).
        """
        if root is None or not isinstance(root, Tag):
            raise TypeError("root must be a BeautifulSoup Tag")

        # Helper: avoid deleting main content container if requested
        def contains_main(tag: Tag) -> bool:
            if not keep_main:
                return False
            if tag.attrs and str(tag.attrs.get("role", "")).strip().lower() == "main":
                return True
            return bool(tag.find(attrs={"role": "main"}))

        # 1) Remove obvious hidden elements by attributes and inline styles
        # Materialize list first to avoid mutation-during-iteration issues.
        candidates = list(root.find_all(True))

        to_remove = []
        for el in candidates:
            if not isinstance(el, Tag) or not getattr(el, "attrs", None):
                continue

            if contains_main(el):
                continue

            attrs = el.attrs
            style = str(attrs.get("style") or "")

            # hidden attribute: <div hidden>
            if "hidden" in attrs:
                to_remove.append(el)
                continue

            # aria-hidden
            aria_hidden = str(attrs.get("aria-hidden") or "").strip().lower()
            if aria_hidden == "true":
                to_remove.append(el)
                continue

            # Inline style hidden signals
            if self._style_has_hidden_signals(style):
                to_remove.append(el)
                continue

            # Off-screen heuristic
            if self._is_offscreen(style):
                to_remove.append(el)
                continue

            # Zero-size attributes heuristic
            if self._has_zero_sized_attrs(el):
                to_remove.append(el)
                continue

            # 2) Collapsed accordions/disclosures (heuristics)
            # Common patterns: aria-expanded="false", <details> without open, aria-hidden sections.
            aria_expanded = str(attrs.get("aria-expanded") or "").strip().lower()
            if aria_expanded == "false":
                # Remove only if it doesn't contain meaningful text (avoid deleting actual content that is collapsed)
                txt = self._norm(el.get_text(" ", strip=True))
                if len(txt) < 120:
                    to_remove.append(el)
                    continue

            if el.name == "details" and "open" not in attrs:
                txt = self._norm(el.get_text(" ", strip=True))
                if len(txt) < 200:
                    to_remove.append(el)
                    continue

            # Some frameworks use these
            for k in ("data-collapsed", "data-expanded", "data-state"):
                v = str(attrs.get(k) or "").lower()
                if v in {"collapsed", "closed", "false"}:
                    txt = self._norm(el.get_text(" ", strip=True))
                    if len(txt) < 200:
                        to_remove.append(el)
                        break

        # Remove (deep) in a second pass
        # Use decompose() to remove tag + descendants fully.
        for el in to_remove:
            if getattr(el, "attrs", None) is not None:
                el.decompose()

        # 3) Optional: remove duplicate navigation / menu-like blocks (even if not hidden)
        if drop_duplicate_nav:
            nav_removed = 0
            # Recompute after deletions
            for el in list(root.find_all(True)):
                if nav_removed >= max_nav_removals:
                    break
                if not isinstance(el, Tag) or not getattr(el, "attrs", None):
                    continue
                if contains_main(el):
                    continue
                if self._looks_like_duplicate_nav(el):
                    el.decompose()
                    nav_removed += 1

        return root

    def remove_chrome_sections(self, root: Tag) -> Tag:
        """
        Remove common page-chrome elements (nav/header/footer/etc.) and tags by ARIA role.
        Safe against BeautifulSoup objects being decomposed while iterating.
        """
        if root is None or not isinstance(root, Tag):
            raise TypeError("root must be a BeautifulSoup Tag")

        # 1) Remove by tag name (materialize list before decomposing)
        for t in CHROME_TAGS:
            for el in list(root.find_all(t)):
                el.decompose()

        # 2) Remove by role attribute (materialize list before decomposing)
        role_elems = list(root.find_all(attrs={"role": True}))
        for el in role_elems:
            # el may have been decomposed by earlier operations; be defensive
            if not isinstance(el, Tag) or not getattr(el, "attrs", None):
                continue

            role_val = el.attrs.get("role")
            # BS4 can store attribute values as a string or a list
            if isinstance(role_val, (list, tuple)):
                roles = {str(r).strip().lower() for r in role_val}
            else:
                roles = {str(role_val).strip().lower()}

            if roles & CHROME_ROLES:
                el.decompose()

        return root
    
    def remove_svg(self, root: Tag) -> Tag:
        for name in SVG_TAGS:
            for el in root.find_all(name):
                el.decompose()
        return root

    def strip_data_attributes(self, root: Tag) -> Tag:
        for el in root.find_all(True):
            for attr in list(el.attrs.keys()):
                if attr.lower().startswith("data-"):
                    del el.attrs[attr]
        return root

    def remove_noise_text_blocks(self, root: Tag) -> Tag:
        # Remove whole elements whose text matches noise patterns
        for el in root.find_all(True):
            txt = el.get_text(" ", strip=True)
            if not txt:
                continue
            if any(p.search(txt) for p in NOISE_TEXT_PATTERNS):
                # be conservative: only remove small-ish blocks to avoid deleting real content
                if len(txt) < 200:
                    el.decompose()
        return root

    def remove_non_content_tags(self, root: Tag, extra_tags: set[str] | None = None) -> Tag:
        """
        Mutates the DOM in-place by removing explicit non-content tags (and all their children).

        Args:
            root: BeautifulSoup Tag that represents the root of your DOM subtree (e.g., soup.html, soup.body).
            extra_tags: Optional set of additional tag names to remove.

        Returns:
            The same root Tag (for convenience), after cleaning.
        """
        if root is None or not isinstance(root, Tag):
            raise TypeError("root must be a BeautifulSoup Tag (e.g., soup.html or soup.body)")

        tags_to_remove = set(NON_CONTENT_TAGS)
        if extra_tags:
            tags_to_remove |= {t.lower() for t in extra_tags}

        # Find *all* matching tags under root, then decompose them.
        # `decompose()` removes the tag and destroys it (frees memory) including descendants.
        for name in tags_to_remove:
            for el in root.find_all(name):
                el.decompose()

        return root


    def strip_presentation_attributes(self, root: Tag, extra_attrs: set[str] | None = None) -> Tag:
        """
        Remove presentation/styling attributes from all elements in the DOM subtree.

        Examples of removed attributes:
            style, class, align, bgcolor, width, height, etc.

        Args:
            root: BeautifulSoup Tag (e.g., soup.html or soup.body)
            extra_attrs: optional additional attribute names to strip

        Returns:
            The same root Tag (mutated in-place).
        """
        if root is None or not isinstance(root, Tag):
            raise TypeError("root must be a BeautifulSoup Tag")

        attrs_to_remove = set(PRESENTATION_ATTRS)
        if extra_attrs:
            attrs_to_remove |= {a.lower() for a in extra_attrs}

        # Walk through every tag in the subtree
        for el in root.find_all(True):  # True = all tags
            # Copy keys first to avoid runtime modification issues
            for attr in list(el.attrs.keys()):
                if attr.lower() in attrs_to_remove:
                    del el.attrs[attr]

        return root
    
    def parse_dom(self, html: str) -> BeautifulSoup:
        # "lxml" is fast if installed; otherwise fallback to built-in "html.parser"
        try:
            return BeautifulSoup(html, "lxml")
        except Exception:
            return BeautifulSoup(html, "html.parser")
        
    def absolutize_links(self, root: Tag, base_url: str) -> None:
        """Turn relative href/src into absolute so your extracted metadata is consistent."""
        for a in root.find_all("a", href=True):
            a["href"] = urljoin(base_url, a["href"])
        for img in root.find_all("img", src=True):
            img["src"] = urljoin(base_url, img["src"])

    def normalize_text(self, text: str) -> str:
        return " ".join(text.split())
    
    def content_hash(self, text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()    

    def extract_text_with_headings(self, root: Tag) -> str:
        """
        RAG-friendly extraction:
        - Keep headings as separators
        - Keep paragraphs and list items
        - Avoid nav-like junk already removed by cleaning
        """
        if root is None or not isinstance(root, Tag):
            raise TypeError("root must be a BeautifulSoup Tag")
        
        parts: list[str] = []

        for el in root.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "p", "li"]):
            txt = el.get_text(" ", strip=True)
            if not txt:
                continue
            # Put headings on their own line for better chunk boundaries later
            if el.name and el.name.startswith("h"):
                parts.append(f"\n{txt}\n")
            else:
                parts.append(txt)

        text = " ".join(parts)
        # Normalize whitespace
        return " ".join(text.split())

    def extract_clean_main_text(
        self,
        soup: BeautifulSoup, 
        page_url: str
    ) -> tuple[str, str, Tag | None]:
        title_tag = soup.find("title")
        page_title = title_tag.get_text(strip=True) if title_tag else "No Title"

        root = soup.body if soup.body else soup
        self. absolutize_links(root, page_url)


        self.remove_non_content_tags(root)
        self.remove_html_comments(root)
        self.remove_hidden_or_nonvisible_content(root)
        self.remove_boilerplate_regions_google_sites(root)
        self.remove_boilerplate_regions(root)

        self.remove_svg(root)
        self.strip_data_attributes(root)
        self.strip_presentation_attributes(root)
        self.remove_noise_text_blocks(root)

    #    best_tag, best_info = identify_main_content_container(root)
    #    main_container = best_tag if best_tag else root

        main_container = root

        text = self.extract_text_with_headings(main_container)
        return text, page_title, main_container