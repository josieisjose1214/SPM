import numpy as np

data = np.load('paperdata/00102_00.npz')
points = data['pts']

if points.shape[1] > 2:
    points = points[:, :2]

def farthest_point_sampling(points, K):
    N = points.shape[0]
    if K >= N:
        return points.copy()
    selected_indices = np.zeros(K, dtype=int)
    distances = np.full(N, np.inf)
    selected_indices[0] = np.random.randint(0, N)

    for i in range(1, K):
        last = points[selected_indices[i-1]]
        dist_to_last = np.linalg.norm(points - last, axis=1)
        distances = np.minimum(distances, dist_to_last)
        selected_indices[i] = np.argmax(distances)
    return points[selected_indices]


K = 25
sampled_points = farthest_point_sampling(points, K)
print(f"采样后 (共 {K} 个)：")
# print(sampled_points)
np.savez('paperdata/g00205_00_fps.npz', sampled_points=sampled_points)