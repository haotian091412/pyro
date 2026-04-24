import argparse
import torch
import torch.nn as nn
import os

import pyro
from pyro.infer import SVI, Trace_ELBO
from pyro.optim import Adam

from vae_model import VAE
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


def setup_data_loaders(batch_size=256, use_cuda=False):
    kwargs = {'num_workers': 1, 'pin_memory': use_cuda}
    
    train_dataset = datasets.MNIST(
        './data', train=True, download=True,
        transform=transforms.ToTensor()
    )
    test_dataset = datasets.MNIST(
        './data', train=False, download=True,
        transform=transforms.ToTensor()
    )
    
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, **kwargs
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, **kwargs
    )
    
    return train_loader, test_loader


def train(args):
    pyro.clear_param_store()
    
    train_loader, test_loader = setup_data_loaders(
        batch_size=256, use_cuda=args.cuda
    )
    
    vae = VAE(z_dim=args.z_dim, hidden_dim=args.hidden_dim, use_cuda=args.cuda)
    
    adam_args = {"lr": args.learning_rate}
    optimizer = Adam(adam_args)
    
    svi = SVI(vae.model, vae.guide, optimizer, loss=Trace_ELBO())
    
    train_elbo = {}
    test_elbo = {}
    
    for epoch in range(args.num_epochs):
        epoch_loss = 0.0
        
        for x, _ in train_loader:
            if args.cuda:
                x = x.cuda()
            epoch_loss += svi.step(x)
        
        normalizer_train = len(train_loader.dataset)
        total_epoch_loss_train = epoch_loss / normalizer_train
        train_elbo[epoch] = total_epoch_loss_train
        
        print(
            "[epoch %03d]  average training loss: %.4f"
            % (epoch, total_epoch_loss_train)
        )
        
        if epoch % args.test_frequency == 0:
            test_loss = 0.0
            for x, _ in test_loader:
                if args.cuda:
                    x = x.cuda()
                test_loss += svi.evaluate_loss(x)
            
            normalizer_test = len(test_loader.dataset)
            total_epoch_loss_test = test_loss / normalizer_test
            test_elbo[epoch] = total_epoch_loss_test
            
            print(
                "[epoch %03d]  average test loss: %.4f" 
                % (epoch, total_epoch_loss_test)
            )
        
        if epoch % args.save_frequency == 0:
            save_model(vae, args, epoch)
    
    save_model(vae, args, args.num_epochs)
    
    return vae


def save_model(vae, args, epoch):
    model_dir = "./models"
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
    
    model_path = os.path.join(
        model_dir, 
        f"vae_z{args.z_dim}_h{args.hidden_dim}_ep{epoch}.pt"
    )
    
    torch.save({
        'z_dim': args.z_dim,
        'hidden_dim': args.hidden_dim,
        'use_cuda': args.cuda,
        'state_dict': vae.state_dict()
    }, model_path)
    
    print(f"Model saved to {model_path}")


def load_model(model_path):
    checkpoint = torch.load(model_path, map_location=torch.device('cpu'))
    
    vae = VAE(
        z_dim=checkpoint['z_dim'],
        hidden_dim=checkpoint['hidden_dim'],
        use_cuda=checkpoint.get('use_cuda', False)
    )
    
    vae.load_state_dict(checkpoint['state_dict'])
    vae.eval()
    
    return vae


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train VAE for latent space interaction")
    parser.add_argument(
        "-n", "--num-epochs", default=50, type=int, help="number of training epochs"
    )
    parser.add_argument(
        "-tf", "--test-frequency", default=5, type=int, help="how often we evaluate the test set"
    )
    parser.add_argument(
        "-sf", "--save-frequency", default=10, type=int, help="how often we save the model"
    )
    parser.add_argument(
        "-lr", "--learning-rate", default=1.0e-3, type=float, help="learning rate"
    )
    parser.add_argument(
        "--cuda", action="store_true", default=False, help="whether to use cuda"
    )
    parser.add_argument(
        "--z-dim", default=2, type=int, help="dimension of latent space (2-8)"
    )
    parser.add_argument(
        "--hidden-dim", default=400, type=int, help="dimension of hidden layers"
    )
    args = parser.parse_args()
    
    # Validate z_dim is between 2 and 8
    if args.z_dim < 2 or args.z_dim > 8:
        raise ValueError("z_dim must be between 2 and 8")
    
    model = train(args)
