# SPM
SPM复现:主要是SPM部分语义点对应的复现
论文链接：http://arxiv.org/abs/2505.16977
作者代码：https://github.com/HiDream-ai/SPM-Diff
## Preparation
### Dataset
- VITON-HD:pixel(512*384)
- DressCode:pixel(512)
### Semantic Point Matching
主要对应论文Section 3.2.2的Point Sampling部分
Pipeline：
- 使用Superpoint进行P_G的初步采样，再使用最远点采样筛选K=25个语义点；
- 利用GP-VTON实现对flow(M_{G->H})的生成：使用test_warping.py；
- 实现语义点对应和绘图：point2point.py
