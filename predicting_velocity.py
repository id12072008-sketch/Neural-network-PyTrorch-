import torch
import torch.nn as nn

torch.manual_seed(42)

class Velocity_model(nn.Module):
    def __init__(self):
        super().__init__()
        self.net_time=nn.Sequential(
            nn.Linear(3,64),
            nn.Tanh(),
            nn.Linear(64,64),
            nn.Tanh(),
            nn.Linear(64,64),
            nn.Tanh(),
            nn.Linear(64,1)
        )

        self.net_acceleration=nn.Sequential(
            nn.Linear(2,64),
            nn.Tanh(),
            nn.Linear(64,64),
            nn.Tanh(),
            nn.Linear(64,64),
            nn.Tanh(),
            nn.Linear(64,1)
        )

    def forward(self,distance,initial_velocity,second_velocity):

        input_time=torch.cat([distance,initial_velocity,second_velocity],dim=1)

        input_acceleration=torch.cat([initial_velocity,second_velocity],dim=1)

        return [self.net_time(input_time),self.net_acceleration(input_acceleration)]
    
def physical_loss(model,distance,initial_velocity,second_velocity):

    second_velocity=second_velocity.requires_grad_(True)

    time=model(distance,initial_velocity,second_velocity)[0]

    acceleration=model(initial_velocity,second_velocity)[1]

    displacement_second=second_velocity*time

    dy_dx_second=torch.autograd.grad(

        inputs=second_velocity,
        
        outputs=displacement_second,
        
        grad_outputs=torch.ones_like(displacement_second),
        
        create_graph=True
    
    )[0]

    equation = time*(initial_velocity - second_velocity) + acceleration*time**2/2

    return torch.mean((distance - equation)**2) + torch.mean((second_velocity-dy_dx_second)**2)

def initial_loss_condition(model,distance,initial_velocity,second_velocity):

    time0=model(distance,initial_velocity,second_velocity)[0]

    second_velocity=second_velocity.requires_grad_(True)

    dy_dx_second=torch.autograd.grad(
        inputs=time0,
        outputs=second_velocity,
        grad_outputs=torch.ones_like(second_velocity),
        create_graph=True
    )[0]

    return torch.mean((dy_dx_second-time0)**2) + torch.mean(time0**2) + torch.mean((second_velocity-initial_velocity)**2)

def train_catch(model,epochs=2000,lr=3e-3):
    optimizer=torch.optim.Adam(model.parameters(),lr=lr)

    distance_first=torch.linspace(10,100,20)

    initial_velocity_first=torch.linspace(10,20,20)

    second_velocity_first=torch.linspace(10,20,20)

    D,I,S=torch.meshgrid(distance_first,initial_velocity_first,second_velocity_first,indexing='ij')

    distance=D.reshape(-1,1)

    initial_velocity=I.reshape(-1,1)

    second_velocity=S.reshape(-1,1)

    for epoch in range(epochs):
        optimizer.zero_grad()

        phys_loss=physical_loss(model,distance,initial_velocity,second_velocity)

        init_loss=initial_loss_condition(model,distance,initial_velocity,second_velocity)

        loss=phys_loss + init_loss

        loss.backward()

        optimizer.step()

        if epoch%200==0:
            print(
                f'epoch {epoch:6d} | '
                f'physics loss: {phys_loss.item():.6f} | '
                f'IC loss: {init_loss.item():.6f}'
            )

model=Velocity_model()

train_catch(model)