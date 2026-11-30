import torch
import torch.nn as nn
import math
import numpy
import os

torch.manual_seed(42)

class Machine(nn.Module):
    def __init__(self):
        super().__init__()
        self.net_x=nn.Sequential(
            nn.Linear(3,64),
            nn.Tanh(),
            nn.Linear(64,64),
            nn.Tanh(),
            nn.Linear(64,64),
            nn.Tanh(),
            nn.Linear(64,1)
        )

        self.net_y=nn.Sequential(
            nn.Linear(3,64),
            nn.Tanh(),
            nn.Linear(64,64),
            nn.Tanh(),
            nn.Linear(64,64),
            nn.Tanh(),
            nn.Linear(64,1)
        )

    def forward(self,t,velocity,angle):
        input=torch.cat([t,velocity,angle],dim=1)
        return [self.net_x(input),self.net_y(input)]
    
def physical_loss(model,t,velocity,angle):
    t=t.requires_grad_(True)

    velocity=velocity.requires_grad_(True)

    angle=angle.requires_grad_(True)

    x=model(t,velocity,angle)[0]

    y=model(t,velocity,angle)[1]

    dy_dx_x=torch.autograd.grad(
        inputs=t,
        outputs=x,
        grad_outputs=torch.ones_like(x),
        create_graph=True
    )[0]

    dy_dx_y=torch.autograd.grad(
        inputs=t,
        outputs=y,
        grad_outputs=torch.ones_like(y),
        create_graph=True
    )[0]

    d2y_dx2_x=torch.autograd.grad(
        inputs=t,
        outputs=dy_dx_x,
        grad_outputs=torch.ones_like(dy_dx_x),
        create_graph=True
    )[0]

    d2y_dx2_y=torch.autograd.grad(
        inputs=t,
        outputs=dy_dx_y,
        grad_outputs=torch.ones_like(dy_dx_y),
        create_graph=True
    )[0]

    g=-9.81

    return torch.mean(d2y_dx2_x**2) + torch.mean((g-d2y_dx2_y)**2)

def initial_condition_loss(model,velocity,angle):
    t0=torch.zeros_like(velocity,requires_grad=True)

    velocity=velocity.requires_grad_(True)

    angle=angle.requires_grad_(True)

    x0=model(t0,velocity,angle)[0]

    y0=model(t0,velocity,angle)[1]

    dy_dx_x=torch.autograd.grad(
        inputs=t0,
        outputs=x0,
        grad_outputs=torch.ones_like(x0),
        create_graph=True
    )[0]

    dy_dx_y=torch.autograd.grad(
        inputs=[t0,velocity,angle],
        outputs=y0,
        grad_outputs=torch.ones_like(y0),
        create_graph=True
    )[0]

    initial_velocity_x=velocity*torch.cos(angle)

    intial_velocity_y=velocity*torch.sin(angle)

    return torch.mean(x0**2) +torch.mean(y0**2) + torch.mean((dy_dx_x-initial_velocity_x)**2) + torch.mean((dy_dx_y-intial_velocity_y)**2)

def train_first(model,epochs=20000,lr=1e-3):
    optimizer=torch.optim.Adam(model.parameters(),lr=lr)

    t_first=torch.linspace(0,10,20)

    velocity_first=torch.linspace(0,20,20)

    angle_first=torch.linspace(0,numpy.pi/2,20)

    T,V,A=torch.meshgrid(t_first,velocity_first,angle_first)

    time=T.reshape(-1,1)

    velocity=V.reshape(-1,1)

    angle=A.reshape(-1,1)

    for epoch in range(epochs):
        optimizer.zero_grad()

        phys_loss=physical_loss(model,time,velocity,angle)

        init_loss=initial_condition_loss(model,velocity,angle)

        loss=phys_loss + init_loss

        loss.backward()

        optimizer.step()

        if epoch%2000==0:
            print(
                f'epoch {epoch:6d} | '
                f'physics loss: {phys_loss.item():.6f} | '
                f'IC loss: {init_loss.item():.6f}'
            )

def train_second(model,epochs=20000,lr=1e-3):
    optimizer=torch.optim.Adam(model.parameters(),lr=lr)

    t_first=torch.linspace(0,30,20)

    velocity_first=torch.linspace(0,30,20)

    angle_first=torch.linspace(0,numpy.pi/2,20)

    T,V,A=torch.meshgrid(t_first,velocity_first,angle_first)

    time=T.reshape(-1,1)

    velocity=V.reshape(-1,1)

    angle=A.reshape(-1,1)

    for epoch in range(epochs):
        optimizer.zero_grad()

        phys_loss=physical_loss(model,time,velocity,angle)

        init_loss=initial_condition_loss(model,velocity,angle)

        loss=phys_loss + init_loss

        loss.backward()

        optimizer.step()

        if epoch%200==0:
            print(
                f'epoch {epoch:6d} | '
                f'physics loss: {phys_loss.item():.6f} | '
                f'IC loss: {init_loss.item():.6f}'
            )

def train_third(model,epochs=20000,lr=1e-3):
    optimizer=torch.optim.Adam(model.parameters(),lr=lr)

    t_first=torch.linspace(0,50,20)

    velocity_first=torch.linspace(0,50,20)

    angle_first=torch.linspace(0,numpy.pi/2,20)

    T,V,A=torch.meshgrid(t_first,velocity_first,angle_first)

    time=T.reshape(-1,1)

    velocity=V.reshape(-1,1)

    angle=A.reshape(-1,1)

    for epoch in range(epochs):
        optimizer.zero_grad()

        phys_loss=physical_loss(model,time,velocity,angle)

        init_loss=initial_condition_loss(model,velocity,angle)

        loss=phys_loss + init_loss

        loss.backward()

        optimizer.step()

        if epoch%2000==0:
            print(
                f'epoch {epoch:6d} | '
                f'physics loss: {phys_loss.item():.6f} | '
                f'IC loss: {init_loss.item():.6f}'
            )

model=Machine()

if __name__=='__main__':
    
    if os.path.exists('new_projectiles.pth'):
        model.load_state_dict(torch.load('new_projectiles.pth'))
        print('Model weights loaded from new projectiles.pth - skipping training.')
    else:
        print('No saved weights found - training from scratch.')
        train_first(model)
        train_second(model)
        train_third(model)
        torch.save(model.state_dict(),'new_projectiles.pth')
        print("Model weights saved to new_projectiles.pth")


    t_input=float(input("Type time: "))

    time=torch.tensor([[t_input]])

    v_input=float(input("Type velocity: "))

    velocity=torch.tensor([[v_input]])

    a_input=float(input("Type angle: "))

    angle=torch.tensor([[math.radians(a_input)]])

    with torch.no_grad():
        response=model(time,velocity,angle)

    print(response)