"""Static icons and layout styling shared by the dashboard."""
from pathlib import Path

_ICON_PATHS = {
    "shield": '<path d="M12 22s7-3.5 7-10V5l-7-3-7 3v7c0 6.5 7 10 7 10Z"/><path d="m9 12 2 2 4-4"/>',
    "upload": '<path d="M12 16V4m-4 4 4-4 4 4M4 16v4h16v-4"/>',
    "scan": '<path d="M4 9V4h5m6 0h5v5m0 6v5h-5m-6 0H4v-5M8 12h8"/>',
    "history": '<path d="M4 4v5h5M4.7 15a8 8 0 1 0 .7-7.3L4 9m8-2v5l3 2"/>',
    "chart": '<path d="M4 4v16h16M9 15v-4m4 4V8m4 7V5"/>',
    "check": '<path d="m5 12 4 4L19 6"/>',
    "warning": '<path d="M12 3 2 20h20L12 3Zm0 6v4m0 3h.01"/>',
    "stop": '<circle cx="12" cy="12" r="8"/><path d="m6 6 12 12"/>',
    "question": '<circle cx="12" cy="12" r="9"/><path d="M9 9a3 3 0 1 1 4 3c-1 .4-1 1-1 2m0 3h.01"/>',
    "speaker": '<path d="M4 9v6h4l5 4V5L8 9H4Zm12 0a4 4 0 0 1 0 6m2-8a7 7 0 0 1 0 10"/>',
}


def svg_icon(name: str) -> str:
    """Return a decorative SVG for a trusted icon name."""
    return (
        '<svg aria-hidden="true" focusable="false" width="24" height="24" viewBox="0 0 24 24" '
        'fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" '
        f'stroke-linejoin="round">{_ICON_PATHS[name]}</svg>'
    )


def section_title(icon: str, title: str) -> str:
    """Render a section heading with an SVG and visible text."""
    return f'<h2 class="section-title">{svg_icon(icon)}<span>{title}</span></h2>'


def dashboard_stylesheet() -> str:
    """Read the dashboard CSS on each app run."""
    return Path(__file__).with_name("dashboard.css").read_text(encoding="utf-8")



def dashboard_header() -> str:
    return (
        '<header class="dashboard-hero">'
        '<div class="hero-copy">'
        '<h1>HelmetGuard <span>AI</span></h1>'
        '<p>Helmet detection and fit assessment for uploaded images and webcam snapshots.</p>'
        '</div>'
        '<div class="hero-art" aria-hidden="true">'
        '<svg viewBox="0 0 360 200" focusable="false" fill="none">'
        '<defs><linearGradient id="hgShell" x1="83" y1="54" x2="250" y2="165" gradientUnits="userSpaceOnUse">'
        '<stop stop-color="#1a6267"/><stop offset="1" stop-color="#0c293b"/></linearGradient></defs>'
        '<path class="hero-grid" d="M46 40h267M46 80h267M46 120h267M46 160h267M73 23v150m45-150v150m45-150v150m45-150v150m45-150v150m45-150v150"/>'
        '<circle class="hero-orbit" cx="178" cy="99" r="82"/><circle class="hero-orbit" cx="178" cy="99" r="94"/>'
        '<path class="hero-corners" d="M72 55V28h27m162 0h27v27m0 92v27h-27m-162 0H72v-27"/>'
        '<path class="hero-helmet" d="M100 120V91c0-40 31-67 74-67 45 0 74 28 77 62l3 27 24 22-5 21-46 13h-76l-34-20Z" fill="url(#hgShell)"/>'
        '<path class="hero-visor" d="M246 79l-64 7-23 18 11 22 67-4 17-9m-130-25c4-24 26-44 55-48m-32 110 23 7h56l24-7"/>'
        '<circle class="hero-detail" cx="170" cy="107" r="5"/>'
        '<path class="hero-scan" d="M76 97h204"/>'
        '</svg></div></header>'
    )


def dashboard_footer() -> str:
    return (
        '<footer class="dashboard-footer">'
        f'<span class="footer-brand">{svg_icon("shield")} HelmetGuard AI</span>'
        '<span>Prediction history is stored on this device.</span>'
        '</footer>'
    )
