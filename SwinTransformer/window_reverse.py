def window_reverse(windows, window_size, H, W):
    # 기존의 windows의 경우 [batch * num_window, window_size, window_size, C ]
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    # [ B, num_window, num_window, window_size, window_size, -1]
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    # [B, num_windw, window_size, num_window, window_Size, -1]
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x
    
