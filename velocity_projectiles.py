import torch

import torch.nn as nn

import numpy

torch.manual_seed(42)

class Velocity(nn.Module):
    def __init__(self):
        super().__init__()
        self.net_x=nn.Sequential(
                nn.Linear(2,64),
                nn.Tanh(),
                nn.Linear(64,64),
                nn.Tanh(),
                nn.Linear(64,64),
                nn.Tanh(),
                nn.Linear(64,1)
            )

        self.net_y=nn.Sequential(
            nn.Linear(2,64),
            nn.Tanh(),               
            nn.Linear(64,64),
            nn.Tanh(),
            nn.Linear(64,64),
            nn.Tanh(),
            nn.Linear(64,1)
        )

    def forward(self,velocity,angle):

        input=torch.cat([velocity,angle],dim=1)

        return [self.net_x(input),self.net_y(input)]
    
def physical_loss(Machine,velocity,angle):
        velocity=velocity.requires_grad_(True)

        angle=angle.requires_grad_(True)

        x=Machine(velocity,angle)[0]

        y=Machine(velocity,angle)[1]

        input=[velocity,angle]

        dy_dx_x=torch.autograd.grad(
            inputs=input,
            outputs=x,
            grad_outputs=torch.ones_like(x),
            create_graph=True
        )[0]

        dy_dx_y=torch.autograd.grad(
            inputs=input,
            outputs=y,
            grad_outputs=torch.ones_like(y),
            create_graph=True
        )[0]

        d2y_dx2_x=torch.autograd.grad(
            inputs=input,
            outputs=dy_dx_x,
            grad_outputs=torch.ones_like(dy_dx_x),
            create_graph=True
        )[0]

        d2y_dx2_y=torch.autograd.grad(
            inputs=input,
            outputs=dy_dx_y,
            grad_outputs=torch.ones_like(dy_dx_y),
            create_graph=True
        )[0]

        g=-9.81

        return torch.mean(d2y_dx2_x**2) + torch.mean((g-d2y_dx2_y)**2)

def initial_condition_loss(Machine,velocity,angle):
     velocity=velocity.requires_grad_(True)

     angle=angle.requires_grad_(True)
     
     x0=Machine(velocity,angle)[0]

     y0=Machine(velocity,angle)[1]

     dy_dx_x=torch.autograd.grad(
          inputs=[velocity,angle],
          outputs=x0,
          grad_outputs=torch.ones_like(x0),
          create_graph=True
     )[0]

     dy_dx_y=torch.autograd.grad(
          inputs=[velocity,angle],
          outputs=y0,
          grad_outputs=torch.ones_like(y0),
          create_graph=True
     )[0]

     initial_velocity_x=velocity*torch.cos(angle)

     intial_velocity_y=velocity*torch.sin(angle)

     return torch.mean((dy_dx_x-initial_velocity_x)**2) + torch.mean((dy_dx_y-intial_velocity_y)**2) + torch.mean(x0**2) + torch.mean(y0**2)

def train(Machine,epochs=3000,lr=1e-3):
     optimizer=torch.optim.Adam(Machine.parameters(),lr=lr)

     angle_first=torch.linspace(0,numpy.pi/2,1000)

     velocity_first=torch.linspace(10,50,100)

     V,A=torch.meshgrid(velocity_first,angle_first)

     velocity=V.reshape(-1,1)

     angle=A.reshape(-1,1)

     for epoch in range(epochs):
          optimizer.zero_grad()

          phys_loss=physical_loss(Machine,velocity,angle)

          init_loss=initial_condition_loss(Machine,velocity,angle)

          loss=phys_loss + init_loss

          loss.backward()

          optimizer.step()

          if epoch%200==0:
            print(
                f'epoch {epoch:6d} | '
                f'physics loss: {phys_loss.item():.6f} | '
                f'IC loss: {init_loss.item():.6f}'
            )