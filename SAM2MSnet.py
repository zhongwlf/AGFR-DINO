import torch
import torch.nn as nn
import torch.nn.functional as F
from sam2.build_sam import build_sam2


class Adapter(nn.Module):
    def __init__(self, blk) -> None:
        super(Adapter, self).__init__()
        self.block = blk
        dim = blk.attn.qkv.in_features
        self.prompt_learn = nn.Sequential(
            nn.Linear(dim, 32),
            nn.GELU(),
            nn.Linear(32, dim),
            nn.GELU()
        )

    def forward(self, x):
        prompt = self.prompt_learn(x)
        promped = x + prompt
        net = self.block(promped)
        return net
    

class BasicConv2d(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1):
        super(BasicConv2d, self).__init__()
        self.conv = nn.Conv2d(in_planes, out_planes,
                              kernel_size=kernel_size, stride=stride,
                              padding=padding, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm2d(out_planes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        return x
    

class RFB_modified(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(RFB_modified, self).__init__()
        self.relu = nn.ReLU(True)
        self.branch0 = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
        )
        self.branch1 = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
            BasicConv2d(out_channel, out_channel, kernel_size=(1, 3), padding=(0, 1)),
            BasicConv2d(out_channel, out_channel, kernel_size=(3, 1), padding=(1, 0)),
            BasicConv2d(out_channel, out_channel, 3, padding=3, dilation=3)
        )
        self.branch2 = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
            BasicConv2d(out_channel, out_channel, kernel_size=(1, 5), padding=(0, 2)),
            BasicConv2d(out_channel, out_channel, kernel_size=(5, 1), padding=(2, 0)),
            BasicConv2d(out_channel, out_channel, 3, padding=5, dilation=5)
        )
        self.branch3 = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
            BasicConv2d(out_channel, out_channel, kernel_size=(1, 7), padding=(0, 3)),
            BasicConv2d(out_channel, out_channel, kernel_size=(7, 1), padding=(3, 0)),
            BasicConv2d(out_channel, out_channel, 3, padding=7, dilation=7)
        )
        self.conv_cat = BasicConv2d(4*out_channel, out_channel, 3, padding=1)
        self.conv_res = BasicConv2d(in_channel, out_channel, 1)

    def forward(self, x):
        #print("x",x.shape)
        x0 = self.branch0(x)
        #print("x0",x0.shape)
        x1 = self.branch1(x)
        #print("x1",x1.shape)
        x2 = self.branch2(x)
        #print("x2",x2.shape)
        x3 = self.branch3(x)
        #print("x3",x3.shape)
        x_cat = self.conv_cat(torch.cat((x0, x1, x2, x3), 1))

        x = self.relu(x_cat + self.conv_res(x))
        return x


class SAM2MSNet(nn.Module):
    """SAM2 Hiera-L adapter network for mutually-exclusive segmentation.

    The module returns raw logits. Softmax/argmax belong in evaluation and
    inference code; CrossEntropyLoss must not receive sigmoid probabilities.
    The complete SAM2 model is assembled on ``build_device`` and reduced to its
    image trunk before the caller moves this module to the training device.
    """

    def __init__(
        self,
        checkpoint_path=None,
        num_classes: int = 11,
        build_device: str = "cpu",
        require_pretrained: bool = False,
    ) -> None:
        super(SAM2MSNet, self).__init__()    
        if require_pretrained and checkpoint_path is None:
            raise ValueError(
                "SAM2MSNet requires the official Hiera-L checkpoint for "
                "pretrained training. Set checkpoint_path explicitly."
            )
        model_cfg = "sam2_hiera_l.yaml"
        if checkpoint_path:
            model = build_sam2(model_cfg, str(checkpoint_path), device=build_device)
        else:
            model = build_sam2(model_cfg, device=build_device)
        del model.sam_mask_decoder
        del model.sam_prompt_encoder
        del model.memory_encoder
        del model.memory_attention
        del model.mask_downsample
        del model.obj_ptr_tpos_proj
        del model.obj_ptr_proj
        del model.image_encoder.neck
        self.encoder = model.image_encoder.trunk
        self.num_classes = num_classes

        for param in self.encoder.parameters():
            param.requires_grad = False
        blocks = []
        for block in self.encoder.blocks:
            blocks.append(
                Adapter(block)
                #block
            )
        self.encoder.blocks = nn.Sequential(
            *blocks
        )
        # large
        self.rfb1 = RFB_modified(144, 64)
        self.rfb2 = RFB_modified(288, 64)
        self.rfb3 = RFB_modified(576, 64)
        self.rfb4 = RFB_modified(1152, 64)
        # tiny & small
        """ self.rfb1 = RFB_modified(96, 64)
        self.rfb2 = RFB_modified(192, 64)
        self.rfb3 = RFB_modified(384, 64)
        self.rfb4 = RFB_modified(768, 64) """

        #base+
        """ self.rfb1 = RFB_modified(112, 64)
        self.rfb2 = RFB_modified(224, 64)
        self.rfb3 = RFB_modified(448, 64)
        self.rfb4 = RFB_modified(896, 64) """
        #self.x5_x4 = nn.Sequential(nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.x4_x3 = nn.Sequential(nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.x3_x2 = nn.Sequential(nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.x2_x1 = nn.Sequential(nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True))

        #self.x5_x4_x3 = nn.Sequential(nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.x4_x3_x2 = nn.Sequential(nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.x3_x2_x1 = nn.Sequential(nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True))

        #self.x5_x4_x3_x2 = nn.Sequential(nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.x4_x3_x2_x1 = nn.Sequential(nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64),
                                         nn.ReLU(inplace=True))
        # self.x5_dem_4 = nn.Sequential(nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True))

        # self.x5_x4_x3_x2_x1 = nn.Sequential(nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64),
        #                                  nn.ReLU(inplace=True))
        #largr
        self.x4_dem_4 = nn.Sequential(nn.Conv2d(1152, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64),
                                      nn.ReLU(inplace=True))
        #tiny & small
        """ self.x4_dem_4 = nn.Sequential(nn.Conv2d(768, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64),
                                      nn.ReLU(inplace=True)) """
        #b+
        """ self.x4_dem_4 = nn.Sequential(nn.Conv2d(896, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64),
                                      nn.ReLU(inplace=True)) """
        #self.level3 = nn.Sequential(nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.level2 = nn.Sequential(nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.level1 = nn.Sequential(nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        # self.output4 = nn.Sequential(nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.output3 = nn.Sequential(nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.output2 = nn.Sequential(nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.output1 = nn.Sequential(nn.Conv2d(64, num_classes, kernel_size=3, padding=1))

    def forward(self, x):
        input_size = x.shape[-2:]

        x1, x2, x3, x4 = self.encoder(x)
        x4_temp = x4
        x1, x2, x3, x4 = self.rfb1(x1), self.rfb2(x2), self.rfb3(x3), self.rfb4(x4)
        x4_3 = self.x4_x3(torch.abs(F.interpolate(x4, size=x3.shape[-2:], mode="bilinear", align_corners=False) - x3))
        x3_2 = self.x3_x2(torch.abs(F.interpolate(x3, size=x2.shape[-2:], mode="bilinear", align_corners=False) - x2))
        x2_1 = self.x2_x1(torch.abs(F.interpolate(x2, size=x1.shape[-2:], mode="bilinear", align_corners=False) - x1))
        x4_3_2 = self.x4_x3_x2(torch.abs(F.interpolate(x4_3, size=x3_2.shape[-2:], mode="bilinear", align_corners=False) - x3_2))
        x3_2_1 = self.x3_x2_x1(torch.abs(F.interpolate(x3_2, size=x2_1.shape[-2:], mode="bilinear", align_corners=False) - x2_1))
        x4_3_2_1 = self.x4_x3_x2_x1(torch.abs(F.interpolate(x4_3_2, size=x3_2_1.shape[-2:], mode="bilinear", align_corners=False) - x3_2_1))
        
        
        level3 = x4_3
        level2 = self.level2(x3_2 + x4_3_2)
        level1 = self.level1(x2_1 + x3_2_1 + x4_3_2_1 )
        x4_dem_4 = self.x4_dem_4(x4_temp)
        output3 = self.output3(F.interpolate(x4_dem_4, size=level3.shape[-2:], mode="bilinear", align_corners=False) + level3)
        output2 = self.output2(F.interpolate(output3, size=level2.shape[-2:], mode="bilinear", align_corners=False) + level2)
        output1 = self.output1(F.interpolate(output2, size=level1.shape[-2:], mode="bilinear", align_corners=False) + level1)
        
        return F.interpolate(
            output1, size=input_size, mode="bilinear", align_corners=False
        )
        

if __name__ == "__main__":
    from pathlib import Path

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = Path(__file__).resolve().parent / "Pweight" / "sam2_hiera_large.pt"
    with torch.inference_mode():
        model = SAM2MSNet(
            checkpoint_path=checkpoint,
            num_classes=11,
            build_device="cpu",
            require_pretrained=True,
        ).to(device).eval()
        x = torch.randn(1, 3, 512, 512, device=device)
        out = model(x)
        print(out.shape)
