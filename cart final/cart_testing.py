import math
import pybullet as p
import random,time
physicsClient = p.connect(p.GUI)
p.setGravity(0,0,-9.81)

class trial:
    def __init__(self):
        self.max_speed = 20
        self.theta = 0.0#basket lever angle
        self.omega = 0.0#basket lever speed
        self.lamda = 0.0#cart lever speed
        self.alpha = 0.0#cart,lever angle
        self.v = 0.0
        self.d = 0.0
        self.end = False
        self.reward = 0



def neuron(weights, features, bias):
    output = 0
    for x in range(len(weights)):
        output += weights[x]*features[x]
    output += bias
    return output#apply epsilon of randomness to this

def main(trials,weights):
    plane = p.loadURDF("plane.urdf")
    p.changeDynamics(
        plane,
        -1,
        lateralFriction=2.0
    )
    for i in range(trials):
        print(i)
        episode = []
        cart = p.loadURDF("full_cart_scaled.urdf", [0, 0, 1.1])
    # Free joints
        for x in [2,1]:
            p.setJointMotorControl2(cart, x, p.VELOCITY_CONTROL, force=0)
        
    # Motorised wheels
        for x in [6,3,4,5]:
            p.setJointMotorControl2(cart, x, p.VELOCITY_CONTROL,
                                targetVelocity=0, force=200)
        for x in [3, 4, 5, 6]:
            p.changeDynamics(
                cart,
                x,
                lateralFriction=10.0
            )
        go = trial()
        count = 0
        epsilon = 0.8 * (2.72 ** (-8 * i / trials))
        
        for i in [2]:
            angle = math.radians(random.uniform(-5, 5))
            p.resetJointState(cart, i, angle)
        
        while not go.end:
            #updating inputs
            go.theta= p.getJointState(cart, 2)[0]
            go.alpha = p.getJointState(cart, 1)[0]
            #av's
            go.omega = p.getJointState(cart,2)[1]
            go.lamda = p.getJointState(cart, 1)[1]
            
            go.v = p.getBaseVelocity(cart)[0][0]
            go.d = p.getBasePositionAndOrientation(cart)[0][0]
            mean = neuron(weights,[go.theta,go.omega,go.v,go.d,go.alpha,go.lamda],0)#neurone's decision
            #updating physics
            motor_command = max(-1, min(1, mean))
            for x in [3,4]:
                p.setJointMotorControl2(cart, x, p.VELOCITY_CONTROL,
                                targetVelocity=motor_command * go.max_speed*-1, force=50)
            for x in [5,6]:
                p.setJointMotorControl2(cart, x, p.VELOCITY_CONTROL,
                                targetVelocity=motor_command * go.max_speed, force=50)
            p.stepSimulation()
            time.sleep(1/240)
            #checking for end
            count+=1
            if abs(go.theta)>=math.pi/2 or abs(go.alpha)>=math.pi/2:
                go.end = True#ending epiosde at unrecoverable position
                p.removeBody(cart)
                print(count)
                break
print(main(10,[1227.3782688360984, -2854.901077894128, 195.8485741305915, -162.82288284122296, 806.5251995530793, -274.01262380405814]))
