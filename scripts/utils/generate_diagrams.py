import os
import glob
import base64
import urllib.request
from xml.sax.saxutils import escape

# Find all .mmd files
diagram_dir = os.path.join("docs", "diagrams")
mmd_files = glob.glob(os.path.join(diagram_dir, "**", "*.mmd"), recursive=True)

print(f"Found {len(mmd_files)} .mmd files to process.")

def generate_drawio(mmd_content, output_path):
    escaped_content = escape(mmd_content).replace("\n", "&#xa;")
    drawio_xml = f"""<mxfile host="Electron" modified="2026-07-25T16:00:00.000Z" agent="Mozilla/5.0" version="21.6.8" type="device">
  <diagram id="diagram_id" name="Page-1">
    <mxGraphModel dx="1000" dy="1000" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="850" pageHeight="1100" math="0" shadow="0">
      <root>
        <mxCell id="0" />
        <mxCell id="1" parent="0" />
        <mxCell id="2" value="&lt;h1&gt;Mermaid Source&lt;/h1&gt;&lt;p&gt;Copy this code and use &lt;b&gt;Arrange -&amp;gt; Insert -&amp;gt; Advanced -&amp;gt; Mermaid&lt;/b&gt; in Draw.io to render it.&lt;/p&gt;&lt;hr&gt;&lt;pre&gt;{escaped_content}&lt;/pre&gt;" style="text;html=1;strokeColor=none;fillColor=none;align=left;verticalAlign=top;whiteSpace=wrap;rounded=0;" vertex="1" parent="1">
          <mxGeometry x="40" y="40" width="800" height="600" as="geometry" />
        </mxCell>
      </root>
    </mxGraphModel>
  </diagram>
</mxfile>"""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(drawio_xml)

for mmd_file in mmd_files:
    print(f"Processing {mmd_file}...")
    base_path = os.path.splitext(mmd_file)[0]
    
    with open(mmd_file, "r", encoding="utf-8") as f:
        code = f.read()
    
    # Generate Draw.io
    drawio_path = base_path + ".drawio"
    generate_drawio(code, drawio_path)
    print(f"  Created {drawio_path}")
    
    # Generate SVG and PNG via API
    try:
        # Base64 encode
        b64 = base64.urlsafe_b64encode(code.encode('utf-8')).decode('utf-8')
        
        # SVG
        svg_url = f"https://mermaid.ink/svg/{b64}"
        svg_req = urllib.request.Request(svg_url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(svg_req) as response:
            svg_content = response.read()
            with open(base_path + ".svg", "wb") as f:
                f.write(svg_content)
            print(f"  Created {base_path}.svg")
            
        # PNG (replace /svg/ with /img/ and add bgcolor)
        # Actually /img/ works directly
        png_url = f"https://mermaid.ink/img/{b64}?bgColor=ffffff"
        png_req = urllib.request.Request(png_url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(png_req) as response:
            png_content = response.read()
            with open(base_path + ".png", "wb") as f:
                f.write(png_content)
            print(f"  Created {base_path}.png")
            
        # Also copy PNG to images directory
        img_dir = os.path.join(diagram_dir, "images")
        os.makedirs(img_dir, exist_ok=True)
        img_filename = os.path.basename(base_path) + ".png"
        img_path = os.path.join(img_dir, img_filename)
        with open(img_path, "wb") as f:
            f.write(png_content)
        print(f"  Copied PNG to {img_path}")
            
    except Exception as e:
        print(f"  Error generating images for {mmd_file}: {e}")

print("Done processing all diagrams.")
