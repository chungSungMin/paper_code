import torch

x = torch.tensor([[0, 1, 2],
                  [3, 4, 5],
                  [6, 7, 8]])

# 세로(dim=0)로 1칸, 가로(dim=1)로 2칸 이동
y = torch.roll(x, shifts=(-1, -1), dims=(0, 1))
print(y)
# 출력:
# tensor([[4, 5, 3],
#         [7, 8, 6],
#         [1, 2, 0]])