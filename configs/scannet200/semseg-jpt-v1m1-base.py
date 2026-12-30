_base_ = ["./semseg-jpt-v1m1-small.py"]


# model settings
model = dict(
    backbone_out_channels=256,
    backbone=dict(
        embed_dim=768,
        depth=12,
        num_heads=12,
        up_mlp_dim=256,
    ),
)

# scheduler settings
scheduler = dict(final_div_factor=10.0)
