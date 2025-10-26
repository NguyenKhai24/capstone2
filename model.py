import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class Processor3D(nn.Module):
    """
    Extracting features from 3D data while still keep Time dimension.
    Handles both RGB and RF inputs with configurable CNN layers.
    """
    def __init__(self, input_channels, output_channels=64, output_spatial_size=8):
        super(Processor3D, self).__init__()
        
        # CNN layers for feature extraction
        self.feature_extractor = nn.Sequential(
            nn.Conv3d(input_channels, 16, kernel_size=(3,3,3), stride=(1,1,1), padding=(1,1,1)),
            nn.BatchNorm3d(16), nn.ReLU(inplace=True),
            nn.Conv3d(16, 16, kernel_size=(3,3,3), stride=(1,1,1), padding=(1,1,1)),
            nn.BatchNorm3d(16), nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1,2,2), stride=(1,2,2), padding=(0,0,0)),

            nn.Conv3d(16, 32, kernel_size=(3,3,3), stride=(1,1,1), padding=(1,1,1)),
            nn.BatchNorm3d(32), nn.ReLU(inplace=True),
            nn.Conv3d(32, 32, kernel_size=(3,3,3), stride=(1,1,1), padding=(1,1,1)),
            nn.BatchNorm3d(32), nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1,2,2), stride=(1,2,2), padding=(0,0,0)),

            nn.Conv3d(32, output_channels, kernel_size=(3,3,3), stride=(1,1,1), padding=(1,1,1)),
            nn.BatchNorm3d(output_channels), nn.ReLU(inplace=True),
        )
        
        # Adaptive pooling to ensure consistent output size
        self.adaptive_pool = nn.AdaptiveAvgPool3d((None, output_spatial_size, output_spatial_size))
        
    def forward(self, x):
        # x shape: (B, C, T, D1, D2)
        x = self.feature_extractor(x)
        x = self.adaptive_pool(x)        
        return x    # output shape: (B, Co, T, Do, Do)
    

class Processor2D(nn.Module):
    """
    Extracting features from 2D data while still keep Time dimension.
    Handles both Novelda and UMAIN inputs with configurable CNN layers.
    """
    def __init__(self, output_channels=64, output_spatial_size=8):
        super(Processor2D, self).__init__()
        
        # CNN layers for feature extraction
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=(3,3), stride=(1,1), padding=(1,1)),
            nn.BatchNorm2d(16), nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, kernel_size=(3,3), stride=(1,1), padding=(1,1)),
            nn.BatchNorm2d(16), nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(1,2), stride=(1,2), padding=(0,0)),

            nn.Conv2d(16, 32, kernel_size=(3,3), stride=(1,1), padding=(1,1)),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=(3,3), stride=(1,1), padding=(1,1)),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(1,2), stride=(1,2), padding=(0,0)),

            nn.Conv2d(32, output_channels, kernel_size=(3,3), stride=(1,1), padding=(1,1)),
            nn.BatchNorm2d(output_channels), nn.ReLU(inplace=True),
        )
        
        # Adaptive pooling to ensure consistent output size
        self.adaptive_pool = nn.AdaptiveAvgPool2d((None, output_spatial_size))
        
    def forward(self, x):
        # x shape: (B, T, D)
        x = self.feature_extractor(x)
        x = self.adaptive_pool(x)        
        return x    # output shape: (B, Co, T, Do)
    

class GateModule(nn.Module):
    """
    Gate mechanism to determine importance between RGB and RF modalities
    """
    def __init__(self, time_steps, extracted_channels):
        super(GateModule, self).__init__()
        self.time_steps = time_steps
        self.extracted_channels = extracted_channels
        
        # 2D CNN for temporal processing
        self.temporal_conv = nn.Sequential(
            nn.Conv2d(1, 1, kernel_size=3, padding=1),
            nn.BatchNorm2d(1), nn.ReLU(inplace=True), nn.MaxPool2d(2, 2),

            nn.Conv2d(1, 1, kernel_size=3, padding=1),
            nn.BatchNorm2d(1), nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool2d((10, 10))
        )
        
        # Linear layers for final score
        self.get_score = nn.Sequential(
            nn.Linear(100, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
    
    def forward(self, rgb_features, rf_features):
        """
        Args:
            rgb_features: RGB features of shape (B * T, Co, Do, Do)
            rf_features: RF features of shape (B * T, Co, Do, Do)
        Returns:
            Gate score of shape (B,)
        """
        batch_size = rgb_features.shape[0] // self.time_steps
               
        # Global max pooling to (B * T, Co)
        rgb_pooled = F.adaptive_max_pool2d(rgb_features, (1, 1)).squeeze()
        rf_pooled = F.adaptive_max_pool2d(rf_features, (1, 1)).squeeze()
        
        # Reshape to (B, T, Co)
        rgb_pooled = rgb_pooled.view(batch_size, 1, self.time_steps, self.extracted_channels)
        rf_pooled = rf_pooled.view(batch_size, 1, self.time_steps, self.extracted_channels)
        
        # Concatenate along channel axis to get (B, 1, T, 2 * Co)
        concatenated = torch.cat([rgb_pooled, rf_pooled], dim=-1)
        
        # Apply temporal convolution
        temporal_features = self.temporal_conv(concatenated)
        
        # Flatten and apply get_score
        flattened = temporal_features.view(batch_size, -1).squeeze()
        gate_score = self.get_score(flattened).squeeze(-1)
        
        return gate_score
    

class FusionModule(nn.Module):
    def __init__(self, channels, spatial_size, time_steps, num_heads=8, dropout=0.1):
        super(FusionModule, self).__init__()
        self.channels = channels
        self.spatial_size = spatial_size
        self.time_steps = time_steps
        self.feature_dim = channels * spatial_size * spatial_size
        
        self.pos_encoding = self._create_positional_encoding(time_steps, self.feature_dim)
        
        # MultiheadAttention expects input shape: (seq_len, batch, embed_dim)
        self.multihead_attn = nn.MultiheadAttention(embed_dim=self.feature_dim,
                                                    num_heads=num_heads,
                                                    dropout=dropout,
                                                    batch_first=True)
        
        # LayerNorm and Feedforward for output projection
        self.layer_norm1 = nn.LayerNorm(self.feature_dim)
        self.ff = nn.Sequential(
            nn.Linear(self.feature_dim, self.feature_dim * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.feature_dim * 4, self.feature_dim),
            nn.Dropout(dropout)
        )
        self.layer_norm2 = nn.LayerNorm(self.feature_dim)
        
    def _create_positional_encoding(self, max_len, d_model):
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)  # (1, max_len, d_model)
    
    def forward(self, rgb_features, rf_features, gate_score):
        batch_time = rgb_features.shape[0]
        batch_size = batch_time // self.time_steps
        
        # Reshape to (B, T, feature_dim)
        rgb_seq = rgb_features.view(batch_size, self.time_steps, self.feature_dim)
        rf_seq = rf_features.view(batch_size, self.time_steps, self.feature_dim)
        
        # rgb_seq, rf_seq: (B, T, feature_dim)
        pos_enc = self.pos_encoding.to(rgb_seq.device)

        rgb_seq_pe = rgb_seq + pos_enc  # (B, T, D)
        rf_seq_pe = rf_seq + pos_enc    # (B, T, D)

        # Gate masks: (B, 1, 1) for broadcasting
        rgb_mask = (gate_score >= 0.5).view(-1, 1, 1)
        rf_mask = (gate_score < 0.5).view(-1, 1, 1)

        # Select Q
        Q = rgb_seq_pe * rgb_mask + rf_seq_pe * rf_mask  # where rgb_mask=1 use rgb_seq, else 0
        # Select K and V (opposite of Q)
        K = rf_seq_pe * rgb_mask + rgb_seq_pe * rf_mask
        V = K  # same as K

        # Now feed Q, K, V (shape B, T, D) to multihead attention in batch
        attn_output, _ = self.multihead_attn(Q, K, V)
            
        # Add & Norm
        x = self.layer_norm1(attn_output + Q)
        
        # Feed Forward
        ff_out = self.ff(x)
        
        # Add & Norm
        fused = self.layer_norm2(ff_out + x)
        
        fused_features = fused.squeeze()
        
        return fused_features
    

class DecoderModule(nn.Module):
    """
    Decoder module to convert fused features to PPG waveform.
    Uses MLP to map from (B, T, Co*Do*Do) to (B, T, 1).
    """
    def __init__(self, input_dim, time_steps, hidden_dim=64):
        super(DecoderModule, self).__init__()
        self.input_dim = input_dim
        self.T = time_steps
        
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 4, 1)
        )
        
    def forward(self, fused_features):
        # Input shape: (B, T, Co*Do*Do)
        # Output shape: (B, T)
        B = fused_features.shape[0]
        fused = fused_features.view(B * self.T, self.input_dim)
        ppg_output = self.mlp(fused)
        
        return ppg_output.view(B, self.T)
    

class MultimodalModel(nn.Module):
    """
    Complete multimodal transformer-based model for PPG waveform prediction.
    Combines RGB and RF inputs using gated fusion and transformer attention.
    """
    def __init__(self,
                 rgb_channels=3, 
                 rf_channels=2, 
                 time_steps=64,
                 feature_channels=64,
                 spatial_size=8,
                 num_heads=8,
                 num_layers=4,
                 dropout=0.1,
                 radar='fmcw'):  # Add radar parameter here
        super(MultimodalModel, self).__init__()
        
        self.radar = radar  # Store radar choice
                
        # 1. Unimodal processing
        self.rgb_processor = Processor3D(
            input_channels=rgb_channels,
            output_channels=feature_channels,
            output_spatial_size=spatial_size
        )
        
        self.awr_processor = Processor3D(
            input_channels=rf_channels,
            output_channels=feature_channels,
            output_spatial_size=spatial_size
        )

        self.novelda_processor = Processor2D(
            output_channels=feature_channels,
            output_spatial_size=spatial_size*spatial_size
        )

        self.umain_processor = Processor2D(
            output_channels=feature_channels,
            output_spatial_size=spatial_size*spatial_size
        )

        # 2. Gate module
        self.gate = GateModule(
            time_steps=100,
            extracted_channels=feature_channels
        )
        
        # 3. Fusion module
        self.fusion = FusionModule(
            channels=feature_channels,
            spatial_size=spatial_size,
            time_steps=time_steps,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout=dropout
        )
        
        # 4. Decoder module
        feature_dim = feature_channels * spatial_size * spatial_size
        self.decoder = DecoderModule(
            input_dim=feature_dim,
            time_steps=time_steps
        )
        
    def forward(self, rgb_input, fmcw_input=None, novelda_input=None, umain_input=None):
        """
        Forward pass of the multimodal PPG model.

        Args:
            rgb_input: (B, C, T, H, W) - RGB video input
            fmcw_input: (B, T, C', R, V) - AWR/FMCW radar input (optional)
            novelda_input: (B, T, D) - Novelda radar/time-series input (optional)
            umain_input: (B, T, D) - UMAIN radar/time-series input (optional)

        Returns:
            ppg_output: (B, T) - Predicted PPG waveform
        """
        # Determine batch and time dimensions from available inputs
        if rgb_input is None:
            raise ValueError("rgb_input must be provided")

        B, _, T, H, W = rgb_input.shape

        # 1. Unimodal RGB feature extraction
        # rgb_input shape: (B, C, T, H, W) -> Processor3D expects (B, C, T, H, W)
        rgb_feats_3d = self.rgb_processor(rgb_input)  # (B, Co, T, Do, Do)
        Co = rgb_feats_3d.shape[1]
        Do = rgb_feats_3d.shape[3]

        # reshape to (B*T, Co, Do, Do) used by GateModule
        rgb_features = rgb_feats_3d.permute(0, 2, 1, 3, 4).contiguous().view(B * T, Co, Do, Do)

        # 2. Radar(s) feature extraction according to `radar` parameter
        rf_feature_list = []

        # Helper: convert processor3d output (B,Co,T,Do,Do) -> (B*T,Co,Do,Do)
        def _proc3d_to_bt(x):
            b, c, t, d1, d2 = x.shape
            return x.permute(0, 2, 1, 3, 4).contiguous().view(b * t, c, d1, d2)

        # AWR / FMCW
        if self.radar in ('fmcw', 'awr', 'all') and fmcw_input is not None:
            # fmcw_input expected (B, T, C', R, V) -> permute to (B, C', T, R, V)
            fmcw_proc = fmcw_input.permute(0, 2, 1, 3, 4).contiguous()
            awr_feats = self.awr_processor(fmcw_proc)  # (B, Co, T, Do, Do)
            rf_feature_list.append(_proc3d_to_bt(awr_feats))

        # Novelda (2D style processor)
        if self.radar in ('novelda', 'all') and novelda_input is not None:
            # novelda_input expected (B, T, D) -> reshape to (B*T, 1, D)
            B, T, D = novelda_input.shape
            nd = novelda_input.reshape(B * T, 1, D)  # Directly to (B*T, 1, D)
            novelda_feats = self.novelda_processor(nd)  # (B, Co, T, Do_flat)
            # convert (B,Co,T,Do) -> (B,Co,T,Do,Do) by making square spatial dims
            b, c, t, d = novelda_feats.shape
            novelda_sq = novelda_feats.unsqueeze(-1).expand(b, c, t, d, d).contiguous()
            rf_feature_list.append(_proc3d_to_bt(novelda_sq))

        # UMAIN (2D style processor)
        if self.radar in ('umain', 'all') and umain_input is not None:
            # umain_input expected (B, T, D) -> reshape to (B*T, 1, D)
            B, T, D = umain_input.shape
            um = umain_input.reshape(B * T, 1, D)  # Directly to (B*T, 1, D)
            umain_feats = self.umain_processor(um)  # (B, Co, T, Do_flat)
            b, c, t, d = umain_feats.shape
            umain_sq = umain_feats.unsqueeze(-1).expand(b, c, t, d, d).contiguous()
            rf_feature_list.append(_proc3d_to_bt(umain_sq))

        # If no radar features were computed, create a zero tensor matching rgb_features
        if len(rf_feature_list) == 0:
            rf_features = torch.zeros_like(rgb_features)
        else:
            # Sum/average the selected radar features to produce a single rf_features tensor
            rf_features = torch.stack(rf_feature_list, dim=0).sum(dim=0)

        # 3. Gate score computation
        gate_score = self.gate(rgb_features, rf_features)  # (B,)

        # 4. Feature fusion
        fused_features = self.fusion(rgb_features, rf_features, gate_score)  # (B, T, D)

        # 5. PPG waveform decoding
        ppg_output = self.decoder(fused_features)  # (B, T)

        return ppg_output
    
    def get_gate_score(self, rgb_input, rf_input):
        """
        Get the gate score for interpretability.
        Returns the reliability score (RGB vs RF).
        """
        # Expect rgb_input: (B, C, T, H, W)
        # Expect rf_input: (B, T, C', R, V)
        batch_size, _, time_steps, H, W = rgb_input.shape

        # RGB features: feed as (B, C, T, H, W) to Processor3D
        rgb_feats_3d = self.rgb_processor(rgb_input)  # (B, Co, T, Do, Do)
        Co = rgb_feats_3d.shape[1]
        Do = rgb_feats_3d.shape[3]
        rgb_features = rgb_feats_3d.permute(0, 2, 1, 3, 4).contiguous().view(batch_size * time_steps, Co, Do, Do)

        # RF/AWR features: rf_input (B, T, C', R, V) -> permute to (B, C', T, R, V)
        if rf_input is None:
            rf_features = torch.zeros_like(rgb_features)
        else:
            rf_proc = rf_input.permute(0, 2, 1, 3, 4).contiguous()
            awr_feats = self.awr_processor(rf_proc)  # (B, Co, T, Do, Do)
            rf_features = awr_feats.permute(0, 2, 1, 3, 4).contiguous().view(batch_size * time_steps, Co, Do, Do)

        gate_score = self.gate(rgb_features, rf_features)
        return gate_score



if __name__ == "__main__":
    # Model parameters
    batch_size = 2
    time_steps = 100
    rgb_channels = 3
    rf_channels = 8
    H, W = 80, 80   # RGB image dimensions
    R, V = 20, 128  # RF range and velocity dimensions
    
    # Create model
    model = MultimodalModel(
        rgb_channels=rgb_channels,
        rf_channels=rf_channels,
        time_steps=time_steps,
        feature_channels=time_steps,
        spatial_size=1,
        num_heads=4,
        num_layers=2,
        radar='fmcw'
    )
    
    # Create sample inputs
    rgb_input = torch.randn(batch_size, rgb_channels, time_steps, H, W)
    rf_input = torch.randn(batch_size, time_steps, rf_channels, R, V)
    
    torch.manual_seed(37)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print('Device:', device)

    # Forward pass
    rgb_input = rgb_input.to(device)
    rf_input = rf_input.to(device)
    model = model.to(device)
    ppg_output = model(rgb_input, rf_input)
    
    # Get gate score for interpretability
    gate_score = model.get_gate_score(rgb_input, rf_input)
    
    print(f"RGB input shape: {rgb_input.shape}")
    print(f"RF input shape: {rf_input.shape}")
    print(f"PPG output shape: {ppg_output.shape}")
    print(f"Gate score shape: {gate_score.shape}")
    print(f"Gate score values: {gate_score}")
    
    # Calculate model parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # Get model summary
    from torchinfo import summary
    summary(model, input_data=(rgb_input, rf_input), device=device)