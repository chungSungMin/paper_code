
def window_partition(x, window_size):
    """window_size별로 feature map을 분할합니다.

    Args:
        x (tensor): feature map
        window_size (int): window_size의 크기

    Returns:
        tensor: 분할된 각 윈도우 단위로 x를 변환하여 반환합니다.
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows