"""
Mô hình giả lập (StubModel) dùng cho kiểm thử đơn vị và cổng giao diện T7.1
khi chưa nạp trọng số huấn luyện thật.
"""

import torch
import torch.nn as nn


class StubModel(nn.Module):
    """
    Mô hình giả lập xác định, không cần tệp checkpoint.
    Trả về bản sao của ảnh FBP khởi tạo và sinogram đầu vào để giữ nguyên hợp đồng đầu ra của SOLAR.
    """

    def __init__(self, **kwargs):
        super().__init__()
        # Bỏ qua các tham số ghi đè của mô hình thật (ví dụ scan_impl) khi chạy ở chế độ stub
        self._unused_overrides = kwargs

    def forward(self, fbp_u: torch.Tensor, sino: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Truyền xuôi xác định:
        - fbp_u: (B, 1, 256, 256)
        - sino: (B, 1, 64, 512)
        Trả về: (fbp_u.clone(), sino.clone()) với shape lần lượt (B, 1, 256, 256) và (B, 1, 64, 512).
        """
        # Nhân bản tensor để bảo đảm tách biệt bộ nhớ với đầu vào
        return fbp_u.clone(), sino.clone()
