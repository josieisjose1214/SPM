import numpy as np
import cv2
import matplotlib.pyplot as plt

PG_npz_path= "g00205_00_fps.npz"
flow_npz_path= "mgh00205_00.npz"
garment_image_path = "00205_00.png"
person_image_path= "p00205_00.png"

data_pg = np.load(PG_npz_path)
PG=data_pg["sampled_points"][:,0:2]
PG = PG.astype(np.float32)

data_flow = np.load(flow_npz_path)
flow_norm = data_flow["flow"].astype(np.float32)
H, W, _ = flow_norm.shape

u_norm = flow_norm[..., 0]
v_norm = flow_norm[..., 1]
pts_src_x = (u_norm + 1.0) * (W - 1) / 2.0
pts_src_y = (v_norm + 1.0) * (H - 1) / 2.0

flat_src_x = pts_src_x.reshape(-1)
flat_src_y = pts_src_y.reshape(-1)

PH = []
for (x_g, y_g) in PG:
    xi = int(round(x_g))
    yi = int(round(y_g))

    xi = np.clip(xi, 0, W - 1)
    yi = np.clip(yi, 0, H - 1)

    dx = flat_src_x - x_g
    dy = flat_src_y - y_g
    dist2 = dx*dx + dy*dy
    idx_min = np.argmin(dist2)
    i_min = idx_min // W
    j_min = idx_min % W
    PH.append((j_min, i_min))

PH = np.array(PH, dtype=np.float32)

garment = cv2.imread(garment_image_path)
garment= cv2.resize(garment, (W, H), interpolation=cv2.INTER_LINEAR)
garment = cv2.cvtColor(garment, cv2.COLOR_BGR2RGB)

person = cv2.imread(person_image_path)
person = cv2.resize(person, (W, H), interpolation=cv2.INTER_LINEAR)
person = cv2.cvtColor(person, cv2.COLOR_BGR2RGB)

canvas = np.zeros((H, 2 * W, 3), dtype=np.uint8)
canvas[:, :W, :] = garment
canvas[:, W:, :] = person


for (x_g, y_g) in PG:
    cx = int(round(x_g))
    cy = int(round(y_g))
    cx = np.clip(cx, 0, W - 1)
    cy = np.clip(cy, 0, H - 1)
    cv2.circle(canvas, (cx, cy), radius=4, color=(255, 0, 0), thickness=-1)

for (ph_x, ph_y) in PH:
    cx = int(round(ph_x)) + W
    cy = int(round(ph_y))
    cx = np.clip(cx, W, 2 * W - 1)
    cy = np.clip(cy, 0, H - 1)
    cv2.circle(canvas, (cx, cy), radius=4, color=(0, 0, 255), thickness=-1)

for idx, (x_g, y_g) in enumerate(PG):
    ph_x, ph_y = PH[idx]
    x1 = int(round(x_g))
    y1 = int(round(y_g))
    x2 = int(round(ph_x)) + W
    y2 = int(round(ph_y))
    cv2.line(canvas, (x1, y1), (x2, y2), color=(0, 255, 0), thickness=1)

plt.figure(figsize=(768, 512),dpi=1,frameon=False)
plt.imshow(canvas)
plt.axis("off")
plt.show()
