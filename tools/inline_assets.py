"""Tanam CSS & logo ke dalam HTML situs (hosting memakai proteksi bot yang kadang
membalas file statis dengan halaman HTML). Sumber tetap di site/assets/."""
import base64, pathlib, re
site = pathlib.Path(__file__).resolve().parent.parent / "site"
css = (site / "assets/style.css").read_text(encoding="utf8")
logo = "data:image/svg+xml;base64," + base64.b64encode((site / "assets/logo.svg").read_bytes()).decode()
for page in ["index.html", "cek.html", "cara-kerja.html"]:
    p = site / page
    html = p.read_text(encoding="utf8")
    html = re.sub(r'<link rel="stylesheet" href="assets/style.css">|<style id="site-css">.*?</style>',
                  lambda _: f'<style id="site-css">\n{css}</style>', html, flags=re.S)
    html = re.sub(r'(href|src)="(assets/logo\.svg|data:image/svg\+xml;base64,[^"]+)"', lambda m: f'{m.group(1)}="{logo}"', html)
    p.write_text(html, encoding="utf8")
    print(page, 'site-css' in html, 'assets/logo.svg' in html)
