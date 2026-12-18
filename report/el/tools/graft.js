// Put panel.pdf into the Greek original as Figure 1, as vector content.
// Page 3 draws Figure 1 as the XObject /Im11 in a 371.2 x 266.3 pt box. This replaces /Im11
// with a Form XObject made from page 1 of panel.pdf, scaled to that box, and saves with
// garbage collection, so the old image data is dropped. The page text is not touched.
// usage: mutool run graft.js in.pdf panel.pdf out.pdf
var dst = new PDFDocument(scriptArgs[0]);
var src = new PDFDocument(scriptArgs[1]);
var sp = src.findPage(0);
var W = 371.2, H = 266.3;
var c = sp.get("Contents");
var buf = new Buffer();
if (c.isArray()) { for (var i = 0; i < c.length; i++) { buf.writeBuffer(c.get(i).readStream()); buf.write("\n"); } }
else buf = c.readStream();
var d = dst.newDictionary();
d.put("Type", dst.newName("XObject"));
d.put("Subtype", dst.newName("Form"));
var bbox = dst.newArray(); [0, 0, W, H].forEach(function (v) { bbox.push(v); });
var mtx = dst.newArray(); [1 / W, 0, 0, 1 / H, 0, 0].forEach(function (v) { mtx.push(v); });
d.put("BBox", bbox);
d.put("Matrix", mtx);
d.put("Resources", dst.graftObject(sp.get("Resources")));
var form = dst.addStream(buf, d);
var xo = dst.findPage(2).get("Resources").get("XObject");     // page 3: Figure 1 is drawn as /Im11
print("Im11 was: " + xo.get("Im11").get("Subtype"));
xo.put("Im11", form);
dst.save(scriptArgs[2], "garbage=compact,compress");
print("saved");
