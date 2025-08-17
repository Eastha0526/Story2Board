import cv2
import numpy as np

from skimage.morphology import remove_small_objects
from skimage.filters import threshold_otsu

from typing import Optional
import torch
import torch.nn.functional as F

from diffusers.models.attention_processor import Attention, AttnProcessor2_0

class Story2BoardAttentionProcessorXL(AttnProcessor2_0):
    """Story2Board attention processor for SDXL that implements Reciprocal Attention Value Mixing"""

    def __init__(self):
        super().__init__()
        
    def __call__(
        self,
        attn: Attention,
        hidden_states: torch.FloatTensor,
        encoder_hidden_states: Optional[torch.FloatTensor] = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        temb: Optional[torch.FloatTensor] = None,
        scale: float = 1.0,
        attn_store=None,
        n_prompt_tokens=None,
        n_image_tokens=None,
        ravm_mixing_coef=None,
        first_mixing_block=None,
        last_mixing_block=None,
        first_mixing_denoising_step=None,
        last_mixing_denoising_step=None,
    ) -> torch.FloatTensor:
        
        residual = hidden_states
        
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim

        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)

        batch_size, sequence_length, _ = (
            hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape
        )

        if attention_mask is not None:
            attention_mask = attn.prepare_attention_mask(attention_mask, sequence_length, batch_size)
            attention_mask = attention_mask.view(batch_size, attn.heads, -1, attention_mask.shape[-1])

        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        query = attn.to_q(hidden_states)

        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        elif attn.norm_cross:
            encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)

        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)

        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads

        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        # For SDXL, we need to handle cross-attention differently than FLUX's joint attention
        # We only process when we have cross-attention (encoder_hidden_states is provided from outside)
        if encoder_hidden_states is not None and attn_store is not None:
            # Calculate image token dimensions for SDXL
            # SDXL typically uses 1024x1024 images with 8x8 VAE downsampling = 128x128 = 16384 tokens
            # But we need to adapt to the actual latent size
            latent_height = latent_width = int(hidden_states.shape[1] ** 0.5)
            total_image_tokens = latent_height * latent_width
            n_panel_tokens = total_image_tokens // 2
            
            # For SDXL cross-attention, query comes from image tokens, key/value from text
            # We need to calculate attention scores differently
            attention_probs = F.softmax(torch.matmul(query, key.transpose(-2, -1)) / (head_dim ** 0.5), dim=-1)
            
            # Average across heads for analysis
            avg_attention = attention_probs.mean(dim=1)  # (batch_size, seq_len, text_len)
            
            # For SDXL, we split the image sequence into top and bottom halves
            top_half_end = n_panel_tokens
            bottom_half_start = n_panel_tokens
            
            # Extract attention from top and bottom halves to text
            attn_top_to_text = avg_attention[:, :top_half_end, :]  # (batch_size, n_panel_tokens, text_len)
            attn_bottom_to_text = avg_attention[:, bottom_half_start:bottom_half_start+n_panel_tokens, :]  # (batch_size, n_panel_tokens, text_len)
            
            # Calculate mutual attention by finding correspondence between top and bottom panels
            # We use text attention as an intermediate representation
            mutual_attn_scores = torch.matmul(attn_top_to_text, attn_bottom_to_text.transpose(-2, -1))  # (batch_size, n_panel_tokens, n_panel_tokens)
            
            # Store the mutual attention for processing
            if hasattr(attn_store, 'store_attention_map'):
                # For SDXL, we process each batch item separately
                for i in range(batch_size):
                    # Concatenate to match the expected format for single batch item
                    mut_attn_single = torch.cat([
                        mutual_attn_scores[i:i+1], 
                        mutual_attn_scores[i:i+1].transpose(-2, -1)
                    ], dim=1)
                    attn_store.store_attention_map(mut_attn_single)
                
                # Apply RAVM if in the right step/block range
                if (first_mixing_denoising_step <= attn_store._get_curr_diffusion_step() <= last_mixing_denoising_step and
                    hasattr(attn_store, '_get_curr_trans_block')):
                    
                    current_block = getattr(attn_store, '_current_block_idx', 0)
                    if first_mixing_block <= current_block <= last_mixing_block:
                        
                        # Get aggregated attention maps
                        aggregated_attn = attn_store.aggregate_attn_maps()
                        
                        for i in range(batch_size):
                            # Extract mutual attention for current batch item
                            mut_attn_top = aggregated_attn[i, :n_panel_tokens, :]
                            mut_attn_bottom = aggregated_attn[i, n_panel_tokens:n_panel_tokens*2, :]
                            
                            # Get maximum attention values for each token
                            top_max_attn = mut_attn_top.max(dim=-1).values
                            bottom_max_attn = mut_attn_bottom.max(dim=-1).values
                            
                            # Convert to spatial format for watershed processing
                            spatial_size = int(n_panel_tokens ** 0.5)
                            bottom_spatial = bottom_max_attn.view(spatial_size, spatial_size)
                            
                            # Apply watershed segmentation
                            bottom_np = bottom_spatial.to(torch.float32).cpu().numpy()
                            bottom_labels = self.get_cc_watershed(bottom_np)
                            bottom_labels = torch.from_numpy(bottom_labels).to(device=hidden_states.device, dtype=torch.uint8)
                            
                            # Find correspondence and apply RAVM
                            bottom_flat = bottom_labels.flatten()
                            bottom_indices = torch.where(bottom_flat > 0)[0]
                            
                            if len(bottom_indices) > 0:
                                # Find corresponding top tokens through mutual attention
                                bottom_to_top_attn = mut_attn_bottom[bottom_indices, :]  # (k, n_panel_tokens)
                                top_matches = bottom_to_top_attn.argmax(dim=-1)  # (k,)
                                
                                # Apply RAVM mixing to value embeddings
                                # Map from image space back to sequence space
                                bottom_seq_indices = bottom_half_start + bottom_indices
                                top_seq_indices = top_matches
                                
                                # Blend value embeddings
                                save_values = value[i, :, bottom_seq_indices, :]  # (heads, k, head_dim)
                                paste_values = value[i, :, top_seq_indices, :]  # (heads, k, head_dim)
                                
                                blended_values = (1 - ravm_mixing_coef) * save_values + ravm_mixing_coef * paste_values
                                value[i, :, bottom_seq_indices, :] = blended_values

        # Continue with standard attention computation
        hidden_states = F.scaled_dot_product_attention(
            query, key, value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False, scale=None
        )

        hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        hidden_states = hidden_states.to(query.dtype)

        # linear proj
        hidden_states = attn.to_out[0](hidden_states)
        # dropout
        hidden_states = attn.to_out[1](hidden_states)

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)

        if attn.residual_connection:
            hidden_states = hidden_states + residual

        hidden_states = hidden_states / attn.rescale_output_factor

        return hidden_states

    def otzu_binarize(self, image):
        # Normalize image between 0 and 1
        image = (image - image.min()) / (image.max() - image.min() + 1e-8)
        # Threshold the image to separate clumps
        thresh = threshold_otsu(image)
        _, binary = cv2.threshold(image, thresh, 1, cv2.THRESH_BINARY)
        binary = (binary * 255).astype(np.bool_)
        return binary, thresh

    def get_cc_watershed(self, image, min_size=9):
        """
        Watershed + remove small components (default: removes clusters smaller than 3x3).
        
        Args:
            image (np.ndarray): Input binary or grayscale image
            min_size (int): Minimum number of pixels per component to keep
        
        Returns:
            labels (np.ndarray): Labeled connected components after watershed
        """
        # We ignore a small margin on the borders of the image, as for SDXL it usually is
        # decorative and does not contain image content. Without this, Reciprocal Attention can
        # be more noisy.
        margin = max(1, image.shape[0] // 32)  # Adaptive margin based on image size
        image[:margin, :] = 0
        image[-margin:, :] = 0
        image[:, :margin] = 0
        image[:, -margin:] = 0
        
        # Step 1: Otsu Binarization
        binary, _ = self.otzu_binarize(image)
        
        binary = remove_small_objects(binary, min_size=min_size)
        return binary.astype(np.uint8)