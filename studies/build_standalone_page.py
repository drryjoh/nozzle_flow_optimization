"""Build page/standalone.html: the results page as a single file with its data embedded.

Usage (from the repository root): python studies/build_standalone_page.py"""
import os
s = open("page/index.html", encoding="utf-8").read()
names = ["pipe.json", "freeform.json", "freeform_fields.json", "family_gradient_theta20.json", "family_bo_theta5.json", "family_search.json"]
parts = ",\n".join(f'"{n}": ' + open("page/" + n, encoding="utf-8").read().replace("</", "<\\/") for n in names)
inj = "<script>\nconst __DATA = {" + parts + "};\nconst __fetch = window.fetch;\nwindow.fetch = u => (u in __DATA) ? Promise.resolve({ ok: true, json: () => Promise.resolve(__DATA[u]) }) : __fetch(u);\n</script>\n"
a = '<link rel="stylesheet" href="https://cdnjs'
assert s.count(a) == 1
s = s.replace(a, inj + a)
open("page/standalone.html", "w", encoding="utf-8", newline="\n").write(s)
print(os.path.getsize("page/standalone.html") / 1e6, "MB")
