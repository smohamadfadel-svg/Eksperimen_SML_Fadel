"""Isi identitas di seluruh proyek. Jalankan SEKALI sebelum push ke GitHub.

python setup_identitas.py "Nama-Kamu" user_dicoding user_dagshub nama_repo_dagshub user_dockerhub
"""
import sys
from pathlib import Path

if len(sys.argv) != 6:
    sys.exit(__doc__)

name, dicoding, dagshub, repo, docker = sys.argv[1:]
replacements = {"Nama-siswa": name, "USERNAME_DICODING": dicoding,
                "USERNAME_DAGSHUB": dagshub, "NAMA_REPO": repo,
                "USERNAME_DOCKERHUB": docker}
root = Path(__file__).resolve().parent
suffixes = {".py", ".yml", ".yaml", ".json", ".txt", ".md", ".ipynb"}

for path in root.rglob("*"):
    if path.is_file() and path.suffix in suffixes and path != Path(__file__).resolve():
        text = path.read_text(encoding="utf-8")
        for old, new in replacements.items():
            text = text.replace(old, new)
        path.write_bytes(text.encode("utf-8"))

# Rename dari yang paling dalam agar path induk tetap valid.
for path in sorted(root.rglob("*Nama-siswa*"), key=lambda p: len(p.parts), reverse=True):
    path.rename(path.with_name(path.name.replace("Nama-siswa", name)))
print("Identitas berhasil diisi.")
