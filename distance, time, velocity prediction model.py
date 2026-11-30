import torch
import torch.nn as nn
import os

torch.manual_seed(42)

class Velocity_model(nn.Module):
    def __init__(self):
        super().__init__()
        self.net_displacement_first=nn.Sequential(
            nn.Linear(3,64),
            nn.Tanh(),
            nn.Linear(64,64),
            nn.Tanh(),
            nn.Linear(64,64),
            nn.Tanh(),
            nn.Linear(64,1)
        )

        self.net_displacement_second=nn.Sequential(
            nn.Linear(3,64),
            nn.Tanh(),
            nn.Linear(64,64),
            nn.Tanh(),
            nn.Linear(64,64),
            nn.Tanh(),
            nn.Linear(64,1)
        )

        self.net_velocity_first=nn.Sequential(
            nn.Linear(2,64),
            nn.Tanh(),
            nn.Linear(64,64),
            nn.Tanh(),
            nn.Linear(64,64),
            nn.Tanh(),
            nn.Linear(64,1)
        )

        self.net_velocity_second=nn.Sequential(
            nn.Linear(2,64),
            nn.Tanh(),
            nn.Linear(64,64),
            nn.Tanh(),
            nn.Linear(64,64),
            nn.Tanh(),
            nn.Linear(64,1)
        )

    def forward(self,distance,initial_velocity_first,initial_velocity_second,time):
        input_first=torch.cat([distance,initial_velocity_first,time],dim=1)

        input_second=torch.cat([distance,initial_velocity_second,time],dim=1)

        input_velocity_first=torch.cat([initial_velocity_first,time],dim=1)

        input_velocity_second=torch.cat([initial_velocity_second,time],dim=1)

        return [self.net_displacement_first(input_first),self.net_displacement_second(input_second),self.net_velocity_first(input_velocity_first),self.net_velocity_second(input_velocity_second)]

def physical_loss(prediction_model,distance,initial_velocity_first,initial_velocity_second,time):
    time=time.requires_grad_(True)

    s1 = prediction_model.net_displacement_first(torch.cat([distance, initial_velocity_first, time], dim=1))

    v1 = prediction_model.net_velocity_first(torch.cat([initial_velocity_first, time], dim=1))

    s2 = prediction_model.net_displacement_second(torch.cat([distance, initial_velocity_second, time], dim=1))

    v2 = prediction_model.net_velocity_second(torch.cat([initial_velocity_second, time], dim=1))

    dy_dx_d1=torch.autograd.grad(
        inputs=time,
        outputs=s1,
        grad_outputs=torch.ones_like(s1),
        create_graph=True
    )[0]


    dy_dx_d2=torch.autograd.grad(
        inputs=time,
        outputs=s2,
        grad_outputs=torch.ones_like(s2),
        create_graph=True
    )[0]

    return torch.mean((dy_dx_d1-v1)**2) + torch.mean((dy_dx_d2-v2)**2)

def initial_condition_loss(prediction_model,distance,initial_velocity_first,initial_velocity_second):
    time01=torch.zeros_like(initial_velocity_first,requires_grad=True)

    time02=torch.zeros_like(initial_velocity_second,requires_grad=True)

    s01 = prediction_model.net_displacement_first(torch.cat([distance, initial_velocity_first, time01], dim=1))
    
    s02 = prediction_model.net_displacement_second(torch.cat([distance, initial_velocity_second, time02], dim=1))

    dy_dx_d1=torch.autograd.grad(
        inputs=time01,
        outputs=s01,
        grad_outputs=torch.ones_like(s01),
        create_graph=True
    )[0]

    dy_dx_d2=torch.autograd.grad(
        inputs=time02,
        outputs=s02,
        grad_outputs=torch.ones_like(s02),
        create_graph=True
    )[0]

    return torch.mean((initial_velocity_first-dy_dx_d1)**2) + torch.mean((initial_velocity_second-dy_dx_d2)**2)

def train_model_first(prediction_model,epochs=2000,lr=1e-3):
    optimizer=torch.optim.Adam(prediction_model.parameters(),lr=lr)

    time_first=torch.linspace(0,20,10)

    initial_velocity_one=torch.linspace(1,10,10)

    initial_velocity_two=torch.linspace(1,10,10)

    distance_first=torch.linspace(0,25,10)

    T,I_one,I_two,D=torch.meshgrid(time_first,initial_velocity_one,initial_velocity_two,distance_first,indexing='ij')

    distance=D.reshape(-1,1)

    time=T.reshape(-1,1)

    initial_velocity_first=I_one.reshape(-1,1)

    initial_velocity_second=I_two.reshape(-1,1)


    for epoch in range(epochs):
        optimizer.zero_grad()

        phys_loss=physical_loss(prediction_model,distance,initial_velocity_first,initial_velocity_second,time)

        init_loss=initial_condition_loss(prediction_model,distance,initial_velocity_first,initial_velocity_second)

        loss=phys_loss + init_loss

        loss.backward()

        optimizer.step()

        if epoch%200==0:
            print(
                f'epoch {epoch:6d} | '
                f'physics loss: {phys_loss.item():.6f} | '
                f'IC loss: {init_loss.item():.6f}'
            )

def train_model_second(prediction_model,epochs=2000,lr=1e-3):
    optimizer=torch.optim.Adam(prediction_model.parameters(),lr=lr)

    time_first=torch.linspace(0,75,10)

    initial_velocity_one=torch.linspace(1,30,10)

    initial_velocity_two=torch.linspace(1,30,10)

    distance_first=torch.linspace(0,60,10)

    T,I_one,I_two,D=torch.meshgrid(time_first,initial_velocity_one,initial_velocity_two,distance_first,indexing='ij')

    distance=D.reshape(-1,1)

    time=T.reshape(-1,1)

    initial_velocity_first=I_one.reshape(-1,1)

    initial_velocity_second=I_two.reshape(-1,1)


    for epoch in range(epochs):
        optimizer.zero_grad()

        phys_loss=physical_loss(prediction_model,distance,initial_velocity_first,initial_velocity_second,time)

        init_loss=initial_condition_loss(prediction_model,distance,initial_velocity_first,initial_velocity_second)

        loss=phys_loss + init_loss

        loss.backward()

        optimizer.step()

        if epoch%200==0:
            print(
                f'epoch {epoch:6d} | '
                f'physics loss: {phys_loss.item():.6f} | '
                f'IC loss: {init_loss.item():.6f}'
            )


def train_model_third(prediction_model,epochs=2000,lr=1e-3):
    optimizer=torch.optim.Adam(prediction_model.parameters(),lr=lr)

    time_first=torch.linspace(0,100,10)

    initial_velocity_one=torch.linspace(1,60,10)

    initial_velocity_two=torch.linspace(1,60,10)

    distance_first=torch.linspace(0,80,10)

    T,I_one,I_two,D=torch.meshgrid(time_first,initial_velocity_one,initial_velocity_two,distance_first,indexing='ij')

    distance=D.reshape(-1,1)

    time=T.reshape(-1,1)

    initial_velocity_first=I_one.reshape(-1,1)

    initial_velocity_second=I_two.reshape(-1,1)


    for epoch in range(epochs):
        optimizer.zero_grad()

        phys_loss=physical_loss(prediction_model,distance,initial_velocity_first,initial_velocity_second,time)

        init_loss=initial_condition_loss(prediction_model,distance,initial_velocity_first,initial_velocity_second)

        loss=phys_loss + init_loss

        loss.backward()

        optimizer.step()

        if epoch%200==0:
            print(
                f'epoch {epoch:6d} | '
                f'physics loss: {phys_loss.item():.6f} | '
                f'IC loss: {init_loss.item():.6f}'
            )

if __name__=='__main__':
    #if os.path.exists('ai_weights.pth'):
    #    model.load_state_dict(torch.load('ai_weights.pth'))
    #    print("Loaded existing trained weights — skipping training.")
    #else:
    #    print("No saved weights found — training from scratch.")
    #    train(model)

    #torch.save(model.state_dict(),'ai_weights.pth')

    #print("Model weights saved to ai_weights.pth")

    prediction_model=Velocity_model()

    if os.path.exists('catch.pth'):
        prediction_model.load_state_dict(torch.load('catch.pth'))
        print("Loaded existing trained weights — skipping training.")
    else:
        print("No saved weights found — training from scratch.")
        train_model_first(prediction_model)
        train_model_second(prediction_model)
        train_model_third(prediction_model)

        torch.save(prediction_model.state_dict(),'catch.pth')

        print('Model weights saved to catch.pth')

    distance_input=float(input('Enter distance between cars: '))

    initial_velocity_first_input=float(input('Enter v0 of the first car: '))

    initial_velocity_second_input=float(input('Enter v0 of a second car: '))

    time_input=float(input('Enter time of the journey: '))

    distance=torch.tensor([[distance_input]])

    initial_velocity_first=torch.tensor([[initial_velocity_first_input]])

    initial_velocity_second=torch.tensor([[initial_velocity_second_input]])

    time=torch.tensor([[time_input]])

    with torch.no_grad():
        response=prediction_model(distance,initial_velocity_first,initial_velocity_second,time)

    print(response)