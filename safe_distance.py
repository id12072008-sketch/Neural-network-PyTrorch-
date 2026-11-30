import torch
import torch.nn as nn

torch.manual_seed(42)

class Machine_safe_distance(nn.Module):
    def __init__(self):
        super().__init__()
        self.net_safe_distance=nn.Sequential(
            nn.Linear(4,64),
            nn.Tanh(),
            nn.Linear(64,64),
            nn.Tanh(),
            nn.Linear(64,64),
            nn.Tanh(),
            nn.Linear(64,1)
        )

        self.net_displacement_first=nn.Sequential(
            nn.Linear(2,64),
            nn.Tanh(),
            nn.Linear(64,64),
            nn.Tanh(),
            nn.Linear(64,64),
            nn.Tanh(),
            nn.Linear(64,1)
        )

        self.net_displacement_second=nn.Sequential(
            nn.Linear(2,64),
            nn.Tanh(),
            nn.Linear(64,64),
            nn.Tanh(),
            nn.Linear(64,64),
            nn.Tanh(),
            nn.Linear(64,1)
        )

        self.net_decceleration_first=nn.Sequential(
            nn.Linear(2,64),
            nn.Tanh(),
            nn.Linear(64,64),
            nn.Tanh(),
            nn.Linear(64,64),
            nn.Tanh(),
            nn.Linear(64,1)
        )

        self.net_decceleration_second=nn.Sequential(
            nn.Linear(2,64),
            nn.Tanh(),
            nn.Linear(64,64),
            nn.Tanh(),
            nn.Linear(64,64),
            nn.Tanh(),
            nn.Linear(64,1)
        )

        self.net_final_v1=nn.Sequential(
            nn.Linear(3,64),
            nn.Tanh(),
            nn.Linear(64,64),
            nn.Tanh(),
            nn.Linear(64,64),
            nn.Tanh(),
            nn.Linear(64,1)
        )

        self.net_final_v2=nn.Sequential(
            nn.Linear(3,64),
            nn.Tanh(),
            nn.Linear(64,64),
            nn.Tanh(),
            nn.Linear(64,64),
            nn.Tanh(),
            nn.Linear(64,1)
        )

    def forward(self,
                initial_velocity_first,
                initial_velocity_second,
                max_P_first,
                max_P_second,
                max_v1,
                max_v2,
                time
                ):
        return [self.net_decceleration_first(max_P_first,max_v1),
                self.net_decceleration_second(max_P_second,max_v2),
                self.net_displacement_first(initial_velocity_first,
                                            self.net_decceleration_first(max_P_first,max_v1)), 
                self.net_displacement_second(initial_velocity_second, 
                                            self.net_decceleration_second(max_P_second,max_v2)),
                self.net_safe_distance(initial_velocity_first,
                                       initial_velocity_second,
                                       self.net_displacement_first(initial_velocity_first,
                                                                   self.net_decceleration_first(max_P_first,max_v1)),
                                       self.net_displacement_second(initial_velocity_second,
                                                                    self.net_decceleration_second(max_P_second,max_v2))),
                self.net_final_v1(initial_velocity_first,
                                  self.net_decceleration_first(max_P_first,max_v1),
                                  time),
                self.net_final_v2(initial_velocity_second,
                                  self.net_decceleration_second(max_P_second,max_v2),
                                  time)]
    

def physics_loss(model,
                initial_velocity_first,
                initial_velocity_second,
                max_P_first,
                max_P_second,
                max_v1,
                max_v2,
                time):
    time=time.requires_grad_(True)

    final_v1=model(initial_velocity_first,
                initial_velocity_second,
                max_P_first,
                max_P_second,
                max_v1,
                max_v2,
                time
                )[5]

    final_v2=model(initial_velocity_first,
                initial_velocity_second,
                max_P_first,
                max_P_second,
                max_v1,
                max_v2,
                time
                )[6]
    
    s1=model(initial_velocity_first,
                initial_velocity_second,
                max_P_first,
                max_P_second,
                max_v1,
                max_v2,
                time)[2]
    
    s2=model(initial_velocity_first,
                initial_velocity_second,
                max_P_first,
                max_P_second,
                max_v1,
                max_v2,
                time)[3]
    
    d=model(initial_velocity_first,
                initial_velocity_second,
                max_P_first,
                max_P_second,
                max_v1,
                max_v2,
                time)[4]
    
    dy_dx_s1=torch.autograd.grad(
        inputs=time,
        outputs=s1,
        grad_outputs=torch.ones_like(s1),
        create_graph=True
    )[0]

    dy_dx_s2=torch.autograd.grad(
        inputs=time,
        outputs=s2,
        grad_outputs=torch.ones_like(s2),
        create_graph=True
    )[0]

    equality_v1=dy_dx_s1-final_v1

    equality_v2=dy_dx_s2-final_v2

    equality_v=final_v1-final_v2

    equality_d=d-(s1+s2)

    return torch.mean(equality_v**2) + torch.mean(equality_d**2) + torch.mean(equality_v1**2) + torch.mean(equality_v2**2)

def initial_condition_loss(model, 
                initial_velocity_first,
                initial_velocity_second,
                max_P_first,
                max_P_second,
                max_v1,
                max_v2):
    time01=torch.zeros_like(initial_velocity_first,requires_grad=True)

    time02=torch.zeros_like(initial_velocity_first,requires_grad=True)

    s01=model(initial_velocity_first,
                initial_velocity_second,
                max_P_first,
                max_P_second,
                max_v1,
                max_v2,
                time01)
    
    s02=model(initial_velocity_first,
                initial_velocity_second,
                max_P_first,
                max_P_second,
                max_v1,
                max_v2,
                time02)
    
    return torch.mean(s01**2) + torch.mean(s02**2)
