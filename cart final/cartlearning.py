import math
import pybullet as p
import random,time
physicsClient = p.connect(p.DIRECT)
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



def update_weights(weights, episode, learning_rate, sigma):

    gradients = [0.0] * len(weights)

    for step in episode:
        features = step["state"]
        action = step["action"]
        mean = step["mean"]
        G = step["return"]
        for i in range(len(weights)):
            gradients[i] += (G * (action - mean) * features[i]/ sigma**2)
    for i in range(len(weights)):
        weights[i] += learning_rate * gradients[i]
    return weights

def calculate_returns(episode, gamma):

    G = 0

    for step in reversed(episode):

        G = step["reward"] + gamma * G

        step["return"] = G

    return episode

def main(trials):
    #weights = [random.uniform(-1,1),random.uniform(-1,1),random.uniform(-1,1),random.uniform(-1,1),random.uniform(-1,1),random.uniform(-1,1)] #for starting from scratch
    weights = [-531.157529777047, -1755.0023707166542, 157.00603378834936, -2.9392408271424273, 307.69224145578033, 1128.3870713057197]
    plane = p.loadURDF("plane.urdf")
    p.changeDynamics(
        plane,
        -1,
        lateralFriction=2.0
    )
    for i in range(trials):
        episode = []
        cart = p.loadURDF("full_cart_scaled.urdf", [0, 0, 1.1])
    # Free joints
        for x in [2, 1]:
            p.setJointMotorControl2(cart, x, p.VELOCITY_CONTROL, force=0)
        
    # Motorised wheels
        for x in [6,3,4,5]:
            p.setJointMotorControl2(cart, x, p.VELOCITY_CONTROL,
                                targetVelocity=0, force=20)
        for x in [3, 4, 5, 6]:
            p.changeDynamics(
                cart,
                x,
                lateralFriction=2.0
            )
        go = trial()
        episode = []
        epsilon = 0.8 * (2.72 ** (-8 * i / trials))
        for i in [1, 2]:
            angle = math.radians(random.uniform(-45, 45))
            p.resetJointState(cart, i, angle)
        count = 0 
        while not go.end or count<10000:
            #updating inputs
            go.theta= p.getJointState(cart, 2)[0]
            go.alpha = p.getJointState(cart, 1)[0]
            #av's
            go.omega = p.getJointState(cart,2)[1]
            go.lamda = p.getJointState(cart, 1)[1]
            
            go.v = p.getBaseVelocity(cart)[0][0]
            go.d = p.getBasePositionAndOrientation(cart)[0][0]
            mean = neuron(weights,[go.theta,go.omega,go.v,go.d,go.alpha,go.lamda],0)#neurone's decision
            decision = random.gauss(mean, epsilon)
            go.reward = math.cos(go.theta)#setting reward based on theta
            step = {
                'state':[go.theta,go.omega,go.v,go.d,go.alpha,go.lamda],
                'action':decision,
                'reward':go.reward,
                'mean':mean,
                'return':0
                }
            episode.append(step)
            #updating physics
            motor_command = max(-1, min(1, decision))
            for x in [3,4,5,6]:
                p.setJointMotorControl2(cart, x, p.VELOCITY_CONTROL,
                                targetVelocity=motor_command * go.max_speed, force=50)
            
            p.stepSimulation()
            #checking for end
            if abs(go.theta)>=math.pi/2 or abs(go.alpha)>=math.pi/2:
                go.end = True#ending epiosde at unrecoverable position
                p.removeBody(cart)
                break
        #end of each trial
        episode = calculate_returns(episode,0.9)
        update_weights(weights,episode,0.0001,epsilon)
    return weights
print(main(50000))