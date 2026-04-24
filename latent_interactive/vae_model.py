import torch
import torch.nn as nn
import pyro
import pyro.distributions as dist


class Encoder(nn.Module):
    def __init__(self, z_dim, hidden_dim):
        super().__init__()
        self.fc1 = nn.Linear(784, hidden_dim)
        self.fc21 = nn.Linear(hidden_dim, z_dim)
        self.fc22 = nn.Linear(hidden_dim, z_dim)
        self.softplus = nn.Softplus()

    def forward(self, x):
        x = x.reshape(-1, 784)
        hidden = self.softplus(self.fc1(x))
        z_loc = self.fc21(hidden)
        z_scale = torch.exp(self.fc22(hidden))
        return z_loc, z_scale


class Decoder(nn.Module):
    def __init__(self, z_dim, hidden_dim):
        super().__init__()
        self.fc1 = nn.Linear(z_dim, hidden_dim)
        self.fc21 = nn.Linear(hidden_dim, 784)
        self.softplus = nn.Softplus()

    def forward(self, z):
        hidden = self.softplus(self.fc1(z))
        loc_img = torch.sigmoid(self.fc21(hidden))
        return loc_img


class VAE(nn.Module):
    def __init__(self, z_dim=2, hidden_dim=400, use_cuda=False):
        super().__init__()
        self.z_dim = z_dim
        self.hidden_dim = hidden_dim
        self.use_cuda = use_cuda
        
        self.encoder = Encoder(z_dim, hidden_dim)
        self.decoder = Decoder(z_dim, hidden_dim)
        
        if use_cuda:
            self.cuda()

    def model(self, x):
        pyro.module("decoder", self.decoder)
        with pyro.plate("data", x.shape[0]):
            z_loc = torch.zeros(x.shape[0], self.z_dim, dtype=x.dtype, device=x.device)
            z_scale = torch.ones(x.shape[0], self.z_dim, dtype=x.dtype, device=x.device)
            z = pyro.sample("latent", dist.Normal(z_loc, z_scale).to_event(1))
            loc_img = self.decoder.forward(z)
            pyro.sample(
                "obs",
                dist.Bernoulli(loc_img, validate_args=False).to_event(1),
                obs=x.reshape(-1, 784),
            )
            return loc_img

    def guide(self, x):
        pyro.module("encoder", self.encoder)
        with pyro.plate("data", x.shape[0]):
            z_loc, z_scale = self.encoder.forward(x)
            pyro.sample("latent", dist.Normal(z_loc, z_scale).to_event(1))

    def reconstruct_img(self, x):
        z_loc, z_scale = self.encoder(x)
        z = dist.Normal(z_loc, z_scale).sample()
        loc_img = self.decoder(z)
        return loc_img

    def generate_from_z(self, z):
        if not isinstance(z, torch.Tensor):
            z = torch.tensor(z, dtype=torch.float32)
        if self.use_cuda:
            z = z.cuda()
        if z.dim() == 1:
            z = z.unsqueeze(0)
        with torch.no_grad():
            loc_img = self.decoder(z)
        return loc_img

    def sample_z(self, num_samples=1):
        z = torch.randn(num_samples, self.z_dim)
        if self.use_cuda:
            z = z.cuda()
        return z

    def generate_grid(self, z1_range=(-3, 3), z2_range=(-3, 3), grid_size=10):
        if self.z_dim != 2:
            raise ValueError("Grid generation is only supported for 2D latent space")
        
        z1 = torch.linspace(z1_range[0], z1_range[1], grid_size)
        z2 = torch.linspace(z2_range[0], z2_range[1], grid_size)
        
        grid_images = []
        for z2_val in z2:
            row_images = []
            for z1_val in z1:
                z = torch.tensor([[z1_val, z2_val]], dtype=torch.float32)
                if self.use_cuda:
                    z = z.cuda()
                img = self.generate_from_z(z)
                row_images.append(img)
            grid_images.append(torch.cat(row_images, dim=0))
        
        return torch.cat(grid_images, dim=0), (z1, z2)
