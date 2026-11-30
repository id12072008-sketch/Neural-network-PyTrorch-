import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

torch.manual_seed(42)

Omega = 2

class PINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

    def forward(self, t):
        return self.net(t)

def physical_loss(model,t):
    t=t.requires_grad_(True)

    x=model(t)

    dy_dx=torch.autograd.grad(
        inputs=t,
        outputs=x,
        grad_outputs=torch.ones_like(x),
        create_graph=True
    )[0]

    d2y_dx2=torch.autograd.grad(
        inputs=t,
        outputs=dy_dx,
        grad_outputs=torch.ones_like(dy_dx),
        create_graph=True
    )[0]

    equation=d2y_dx2 + (Omega**2)*x

    return torch.mean(equation**2)


def initial_condition_loss(model):
    t0=torch.tensor([[0.0]],requires_grad=True)

    x0=model(t0)

    loss_x0=(1-x0)**2

    dy_dx=torch.autograd.grad(
        inputs=t0,
        outputs=x0,
        grad_outputs=torch.ones_like(x0),
        create_graph=True
    )[0]

    loss_dy_dx=dy_dx**2

    return torch.mean(loss_x0) + torch.mean(loss_dy_dx)

def train(model,epochs=20000,lr=1e-3):
    optimizer=torch.optim.Adam(model.parameters(),lr=lr)

    t = torch.linspace(0, 2*np.pi, 1000).unsqueeze(1)

    for epoch in range(epochs):

        optimizer.zero_grad()

        phys_loss=physical_loss(model,t)
        init_loss=initial_condition_loss(model)

        loss=phys_loss+init_loss

        loss.backward()

        optimizer.step()

        if epoch % 2000==0:
            print(
                f'epoch {epoch:6d} | '
                f'physics loss: {phys_loss.item():.6f} | '
                f'IC loss: {init_loss.item():.6f}'
            )

model=PINN()

train(model)

t_test=torch.linspace(0,2*np.pi,1000).unsqueeze(1)

with torch.no_grad():
    x_pred=model(t_test).numpy()

x_exact=np.cos(2*t_test.numpy())

plt.figure(figsize=(10, 4))
plt.plot(t_test.numpy(), x_exact, label='Exact: cos(2t)', linewidth=2)
plt.plot(t_test.numpy(), x_pred,  label='PINN prediction', linestyle='--', linewidth=2)
plt.xlabel('t')
plt.ylabel('x(t)')
plt.title('PINN vs Exact Solution — Simple Harmonic Oscillator')
plt.legend()
plt.tight_layout()
plt.savefig('pinn_result.png')
plt.show()
print('Plot saved as pinn_result.png')

