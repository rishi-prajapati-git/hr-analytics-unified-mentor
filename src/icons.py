"""
src/icons.py
────────────────────────────────────────────────────────────────────────────────
Custom inline SVG logo & icon library for PAN HR Analytics Dashboard.
Provides crisp vector icons for the brand header, sidebar features, navigation
cards, section headers, and KPI highlights.
────────────────────────────────────────────────────────────────────────────────
"""

BRAND_SHIELD_SVG = """
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 96" width="{size}" height="{size}" fill="none" style="vertical-align:middle;flex-shrink:0;">
  <defs>
    <linearGradient id="panShieldGrad" x1="12" y1="8" x2="80" y2="88" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#1E4080"/>
      <stop offset="100%" stop-color="#0F2244"/>
    </linearGradient>
    <linearGradient id="panAccentGrad" x1="20" y1="18" x2="72" y2="74" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#FF6B3D"/>
      <stop offset="100%" stop-color="#FA4616"/>
    </linearGradient>
  </defs>
  <path d="M48 6L84 19V47C84 69.5 68.4 85.4 48 91C27.6 85.4 12 69.5 12 47V19L48 6Z" fill="url(#panShieldGrad)" stroke="#FA4616" stroke-width="3"/>
  <rect x="27" y="54" width="9" height="17" rx="2.5" fill="#60A5FA"/>
  <rect x="41" y="42" width="9" height="29" rx="2.5" fill="#34D399"/>
  <rect x="55" y="29" width="9" height="42" rx="2.5" fill="url(#panAccentGrad)"/>
  <path d="M27 45L44 32L58 22L68 24" stroke="#FFFFFF" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"/>
  <circle cx="68" cy="24" r="3.5" fill="#FA4616" stroke="#FFFFFF" stroke-width="1.6"/>
</svg>
""".strip()

_SVG_PATHS = {
    "overview": '<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/>',
    "cluster": '<circle cx="8" cy="8" r="3.5"/><circle cx="17" cy="7" r="2.5"/><circle cx="15" cy="17" r="3.5"/><path d="M10.8 10.2L13 14M11.3 7.5H14.5"/>',
    "promotion": '<path d="M3 17l6-6 4 4 8-8"/><path d="M15 7h6v6"/>',
    "retention": '<path d="M12 2l7 3v6c0 5-3.2 9.4-7 11-3.8-1.6-7-6-7-11V5l7-3z"/><path d="M9 12l2 2 4-4"/>',
    "managerial": '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/>',
    "ml": '<rect x="4" y="4" width="16" height="16" rx="3"/><path d="M9 9h6v6H9z"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 15h3M1 9h3M1 15h3"/>',
    "filter": '<polygon points="22 3 2 3 10 12.46 10 19 14 21 14 12.46 22 3"/>',
    "dept": '<rect x="4" y="2" width="16" height="20" rx="2"/><path d="M9 22v-4h6v4M8 6h.01M16 6h.01M12 6h.01M12 10h.01M12 14h.01M16 10h.01M16 14h.01M8 10h.01M8 14h.01"/>',
    "risk": '<path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>',
    "level": '<path d="M12 2L2 7l10 5 10-5-10-5z"/><path d="M2 17l10 5 10-5"/><path d="M2 12l10 5 10-5"/>',
    "overtime": '<circle cx="12" cy="12" r="9"/><polyline points="12 7 12 12 15 15"/>',
    "pulse": '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>',
    "download": '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "book": '<path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/>',
    "check": '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/>',
    "spark": '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>',
}


def brand_logo_svg(size: int = 44) -> str:
    """Return the custom PAN HR Analytics shield SVG at the requested pixel size."""
    return BRAND_SHIELD_SVG.format(size=size)


def svg_icon(name: str, color: str = "#FA4616", size: int = 16) -> str:
    """Return a crisp inline SVG icon by key name."""
    inner = _SVG_PATHS.get(name, _SVG_PATHS["target"])
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2.1" '
        f'stroke-linecap="round" stroke-linejoin="round" '
        f'style="vertical-align:-3px;flex-shrink:0;">{inner}</svg>'
    )
