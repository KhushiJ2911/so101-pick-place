"""Camera-to-action interface. Inputs are measured radians and 128x128 RGB arrays."""
import torch
from vision.train_rgb import ROOT, make, input_fn, encode, OBS_STATE, OBS_ENV_STATE

class VisualACT:
    def __init__(self, mode='native', seeds=(42,43,44), demos=50, calibrate=True):
        from vision.exposure import Exposure
        if calibrate and mode not in ('live','native'):
            raise ValueError('Exposure calibration was validated on overhead inputs only.')
        self.exposure = Exposure() if calibrate else None
        self.mode = mode
        self.models = []
        for seed in seeds:
            p,encoder = make(mode)
            weights,features,mean,std = torch.load(
                ROOT/f'{mode}-{demos}-{seed}.pt',weights_only=True,map_location='cpu')
            p.load_state_dict(weights)
            encoder.load_state_dict(features)
            self.models.append((p.eval(),encoder.eval(),mean,std))
        self.reference = None

    def reset(self,top_rgb):
        if self.exposure:
            self.exposure.reset(top_rgb)
            top_rgb = self.exposure(top_rgb)
        self.reference = input_fn(self.mode)(top_rgb)
        for p,*_ in self.models:
            p.reset()

    @torch.inference_mode()
    def predict(self,joints,live_rgb):
        """Return 22 absolute six-joint targets at 20 Hz. No simulator state is read."""
        if self.reference is None:
            raise RuntimeError('Call reset with the opening overhead image.')
        if self.exposure:
            live_rgb = self.exposure(live_rgb)
        live = input_fn(self.mode)(live_rgb)
        q = torch.tensor(joints,dtype=torch.float32)
        predictions = []
        for p,encoder,m,s in self.models:
            obs = {OBS_STATE:((q-m)/s)[None],
                   OBS_ENV_STATE:encode(encoder,self.reference,live,self.mode)}
            predictions.append(p.predict_action_chunk(obs)[0]*s+m)
        return torch.stack(predictions).mean(0).numpy()
