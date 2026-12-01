"""Offline GeoCLIP 1.2 inference on an explicit ordered coordinate gallery.

No default 100K gallery is loaded. The pretrained location network, image MLP,
CLIP vision projection, and learned logit scale implement the official forward.
"""
import hashlib
import importlib.metadata
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PACKAGE = ROOT / 'cue_extract/.venv/Lib/site-packages/geoclip'
SNAPSHOT = Path.home() / '.cache/huggingface/hub/models--openai--clip-vit-large-patch14/snapshots/32bd64288804d66eefd0ccbe215aa642df71cc41'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def native_contract():
    return dict(backbone='openai/clip-vit-large-patch14', backbone_revision=SNAPSHOT.name,
        processor_class='CLIPProcessor', use_fast=False,
        native_preprocessor=json.loads((SNAPSHOT / 'preprocessor_config.json').read_text()),
        image_path='CLIP.vision_model.pooler_output -> visual_projection -> pretrained GeoCLIP MLP',
        location_path='pretrained GeoCLIP LocationEncoder(gallery GPS); L2 normalized; cached once',
        logits='exp(pretrained logit_scale) * normalized image_features @ normalized location_features.T',
        additional_softmax_temperature=1.0, softmax_dtype='float64', smoothing=0.0,
        logits_dtype='float32', quantization='none', default_gallery_used=False, topk_used=False)


def fingerprint(batch_size):
    sources = [HERE / 'adapter.py', HERE / 'score.py']
    sources += list((PACKAGE / 'model').rglob('*.py'))
    sources += list((PACKAGE / 'model/weights').glob('*.pth'))
    sources += [p for p in SNAPSHOT.iterdir() if p.is_file()]
    versions = {name: importlib.metadata.version(name) for name in
                ['geoclip', 'torch', 'torchvision', 'transformers', 'Pillow', 'numpy']}
    if versions['geoclip'] != '1.2.0':
        raise ValueError('Expected installed GeoCLIP 1.2.0')
    return dict(attacker='geoclip', model='geoclip-1.2.0', tau=1.0, temperature=1.0,
        batch_size=batch_size, native_preprocessing=native_contract(), package_versions=versions,
        source_hashes={str(p.resolve()): sha(p) for p in sources})


class GeoClipScorer:
    def __init__(self, gallery, device='cuda'):
        import torch
        from torch import nn
        from transformers import CLIPModel, AutoProcessor
        from geoclip.model.location_encoder import LocationEncoder
        self.torch = torch
        self.device = device
        torch.manual_seed(0)
        # Avoid reduced precision matrix paths: checks below compare true float32 inference.
        if device == 'cuda':
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        self.clip = CLIPModel.from_pretrained(str(SNAPSHOT), local_files_only=True,
            torch_dtype=torch.float32, attn_implementation='eager').eval().to(device)
        self.processor = AutoProcessor.from_pretrained(str(SNAPSHOT), local_files_only=True, use_fast=False)
        self.mlp = nn.Sequential(nn.Linear(768, 768), nn.ReLU(), nn.Linear(768, 512))
        folder = PACKAGE / 'model/weights'
        self.mlp.load_state_dict(torch.load(folder / 'image_encoder_mlp_weights.pth', map_location='cpu', weights_only=True))
        self.mlp = self.mlp.eval().to(device)
        self.location = LocationEncoder(from_pretrained=False)
        self.location.load_state_dict(torch.load(folder / 'location_encoder_weights.pth', map_location='cpu', weights_only=True))
        self.location = self.location.eval().to(device)
        self.logit_scale = torch.load(folder / 'logit_scale_weights.pth', map_location='cpu', weights_only=True).to(device)
        self.gps = torch.tensor([g['gps'] for g in gallery], dtype=torch.float32, device=device)
        with torch.no_grad():
            self.gps_features = torch.nn.functional.normalize(self.location(self.gps), dim=1)
        self.last_native_info = []
        self.runtime = dict(device=str(device), learned_logit_scale_log=float(self.logit_scale.cpu()),
            learned_logit_scale=float(self.logit_scale.exp().cpu()), gps_features_sha256=self.tensor_sha(self.gps_features),
            native_processor_class=type(self.processor).__name__, attention_implementation='eager',
            gallery_coordinates_shape=list(self.gps.shape), gallery_features_shape=list(self.gps_features.shape),
            torch_cuda_version=torch.version.cuda,
            gpu_name=torch.cuda.get_device_name(0) if device == 'cuda' else None)

    def tensor_sha(self, tensor):
        return hashlib.sha256(tensor.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()

    def pixels(self, images):
        values = self.processor(images=list(images), return_tensors='pt')['pixel_values']
        self.last_native_info = [dict(native_tensor_sha256=self.tensor_sha(v),
            native_tensor_shape=list(v.shape), native_tensor_dtype=str(v.dtype)) for v in values]
        return values.to(self.device)

    def _image_features(self, pixels):
        vision = self.clip.vision_model(pixel_values=pixels)
        projected = self.clip.visual_projection(vision.pooler_output)
        return self.torch.nn.functional.normalize(self.mlp(projected), dim=1)

    def score(self, images):
        with self.torch.no_grad():
            features = self._image_features(self.pixels(images))
            logits = self.logit_scale.exp() * (features @ self.gps_features.T)
        return logits.detach().double().cpu().tolist()

    def verify_equivalence(self, images):
        """Check cached GPS math against official uncached path and batch/single runs."""
        torch = self.torch
        images = list(images)
        with torch.no_grad():
            pixels = self.pixels(images)
            cached = self.logit_scale.exp() * (self._image_features(pixels) @ self.gps_features.T)
            # Official GeoCLIP.forward recomputes location features for each call.
            official = self.logit_scale.exp() * (self._image_features(pixels) @
                torch.nn.functional.normalize(self.location(self.gps), dim=1).T)
            singles = torch.cat([self.logit_scale.exp() *
                (self._image_features(pixels[i:i+1]) @ self.gps_features.T) for i in range(len(images))])
            error = float((cached - official).abs().max().cpu())
            batch_error = float((cached - singles).abs().max().cpu())
            probability_error = float((cached.double().softmax(-1) - singles.double().softmax(-1)).abs().max().cpu())
        if error > 1e-6 or batch_error > 2e-4 or probability_error > 2e-6:
            raise ValueError(f'GeoCLIP equivalence failed: official={error:g}, batch={batch_error:g}, p={probability_error:g}')
        return dict(complete=True, images=len(images), max_official_path_logit_error=error,
            max_batch_logit_error=batch_error, max_batch_probability_error=probability_error,
            official_path_tolerance=1e-6, batch_logit_tolerance=2e-4, batch_probability_tolerance=2e-6,
            official_path='GeoCLIP.forward formula with freshly evaluated GPS network; explicit vision projection for transformers compatibility',
            runtime=self.runtime)

