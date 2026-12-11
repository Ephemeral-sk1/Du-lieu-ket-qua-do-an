import os, cv2, numpy as np
base = r"D:\BKU\doxan\Newfolder\MidAir_PatchCore_Project\datasets"

def list_frames(p):
    out = []
    for r, _, fs in os.walk(p):
        out += [os.path.join(r, f) for f in fs
                if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    return sorted(out)

S = 192
tiles = []
for i in range(1, 14):
    fs = list_frames(os.path.join(base, f"midair{i}.frames"))
    print(i, len(fs))
    col = []
    for idx in (0, len(fs) // 2):
        im = cv2.resize(cv2.imread(fs[idx]), (S, S))
        cv2.putText(im, str(i), (6, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        col.append(im)
    tiles.append(np.vstack(col))

while len(tiles) % 7:
    tiles.append(np.zeros_like(tiles[0]))
rows = [np.hstack(tiles[k:k + 7]) for k in range(0, len(tiles), 7)]
cv2.imwrite("contact.jpg", np.vstack(rows))
print("Xong: contact.jpg")