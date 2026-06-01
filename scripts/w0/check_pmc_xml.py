from pathlib import Path
from lxml import etree

data_dir = Path("data/pmc")

xml_files = list(data_dir.rglob("*.xml"))
print(f"Found {len(xml_files)} XML files")

if not xml_files:
    print("No XML files found. Please put PMC XML files under data/pmc/")
    raise SystemExit

sample_file = xml_files[0]
print(f"Reading: {sample_file}")

tree = etree.parse(str(sample_file))
root = tree.getroot()

title_nodes = root.xpath(".//article-title")
abstract_nodes = root.xpath(".//abstract")
body_nodes = root.xpath(".//body")

title_text = " ".join("".join(node.itertext()).strip() for node in title_nodes[:1])
abstract_text = " ".join("".join(node.itertext()).strip() for node in abstract_nodes[:1])
body_text = " ".join("".join(node.itertext()).strip() for node in body_nodes[:1])

print("\n=== TITLE ===")
print(title_text[:500])

print("\n=== ABSTRACT ===")
print(abstract_text[:1000])

print("\n=== BODY ===")
print(body_text[:1000])
