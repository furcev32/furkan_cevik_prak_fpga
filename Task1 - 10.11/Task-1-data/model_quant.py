import torch
from torch.nn import Module
import torch.nn.functional as F
import torchvision.transforms as transforms
import brevitas.nn as qnn
import argparse
import numpy as np
from losses import SqrHingeLoss
import brevitas.export as bo
import brevitas.quant as bq
import matplotlib.pyplot as plt

class KWS(Module):
    def __init__(self, w_bits=8, a_bits=8):
        super(KWS, self).__init__()
        # TODO: Your model definition here:
        self.bn0 = torch.nn.BatchNorm2d(1)
        self.in_quant = qnn.QuantIdentity(bit_width=a_bits, return_quant_tensor=True)
        self.conv0 = qnn.QuantConv2d(1, 16, 3, padding=1, weight_bit_width=w_bits, bias=True)
        self.relu_c = qnn.QuantReLU(bit_width=a_bits, return_quant_tensor=True)
        self.pool0 = torch.nn.MaxPool2d(2)
        self.fc0 = qnn.QuantLinear(1920, 128, weight_bit_width=w_bits, bias=True)
        self.relu0 = qnn.QuantReLU(bit_width=a_bits, return_quant_tensor=True)
        self.fc1 = qnn.QuantLinear(128, 11, weight_bit_width=w_bits, bias=True)

    def forward(self,x):
        #TODO: Your forward pass here


        x = x.view(x.shape[0], 1, 10, 49)
        x = self.bn0(x)
        x = self.in_quant(x)
        x = self.relu_c(self.conv0(x))
        x = self.pool0(x)
        x = x.reshape(x.shape[0], -1)
        x = self.relu0(self.fc0(x))
        x = self.fc1(x)
        return x

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Quantized model for keyword spotting")
    parser.add_argument("filename", type=str, nargs='?', help="Output file name")
    parser.add_argument("--epochs", type=int, nargs='?',default=100, help="Number of epochs")
    parser.add_argument("--gpu", type=str, nargs='?',default=0, help="Index of GPU if available")
    parser.add_argument("--train", action='store_true', help="Train model")
    parser.add_argument("--seed", type=str, nargs='?',default=5, help="Random seed")
    parser.add_argument("--lr", type=float, nargs="?", default=0.02, help="Learning rate")
    parser.add_argument("--bsize", type=int, nargs='?', default=1000, help="Batchsize")
    parser.add_argument("--wbits", type=int, default=8, help="Weight bit width")
    parser.add_argument("--abits", type=int, default=8, help="Activation bit width")


    args = parser.parse_args()
    bsize = args.bsize
    random_seed = args.seed
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Dataset parameter
    tf_dataset_labels = ['unknown','down', 'go', 'left', 'no', 'off', 'on', 'right', 'stop', 'up', 'yes'] #, 'silence'
    

    #class for preprocessed KWS data
    from torchvision import transforms
    from speechcommands_dataset import SpeechCommandsDataset
    from sklearn.utils import class_weight
    from sklearn.model_selection import train_test_split
    import numpy as np
    
    device = torch.device("cuda:"+str(args.gpu) if torch.cuda.is_available() else "cpu")
    print(device)
    model = KWS(args.wbits, args.abits).to(device)


    #Load and split training data
    data        = np.load("data/kws_train_X.npy")
    labels      = np.load("data/kws_train_Y.npy")
    X_train, X_val, y_train, y_val = train_test_split(data, labels, test_size = 0.2, random_state=random_seed)
    train_set   = SpeechCommandsDataset(X_train, y_train, transform=transforms.Compose([transforms.ToTensor()]))
    val_set     = SpeechCommandsDataset(X_val, y_val, transform=transforms.Compose([transforms.ToTensor()]))
    
    #Load test data
    data        = np.load("data/kws_test_X.npy")
    labels      = np.load("data/kws_test_Y.npy")
    test_set    = SpeechCommandsDataset(data, labels, transform=transforms.Compose([transforms.ToTensor()]))
    
    #get class weights
    class_weights= class_weight.compute_class_weight('balanced',classes=np.unique(y_train), y=y_train)
    class_weights= torch.tensor(class_weights,dtype=torch.float)

    # encapsulate data into dataloader form
    train_loader    = torch.utils.data.DataLoader(dataset=train_set,    batch_size=bsize, shuffle=True)
    val_loader      = torch.utils.data.DataLoader(dataset=val_set,      batch_size=bsize, shuffle=False)
    test_loader     = torch.utils.data.DataLoader(dataset=test_set,     batch_size=bsize, shuffle=False)
    
    # Set your preferred loss function here
    error = torch.nn.CrossEntropyLoss(weight=class_weights).to(device)

    # Set your preferred optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    if args.train:
        highestAcc = torch.tensor(0)
        loss_list = []
        accuracy_list = []
        train_acc_list = []

        for epoch in range(args.epochs):
            model.train()
            error.train()
            train_correct = 0
            train_total = 0
            for images, labels in train_loader:
                # Transfering images and labels to GPU if available
                images, labels = images.to(device), labels.to(device)
            
                prediction = model.forward(images)

                loss = error(prediction, labels)
                # Initializing a gradient as 0 so there is no mixing of gradient among the batches
                optimizer.zero_grad()
                #Propagating the error backward
                loss.backward()
                # Optimizing the parameters
                optimizer.step()
                # Clip weights (if necessary)
                # model.clip_weights(-1,1)

                train_correct += (prediction.argmax(1) == labels).sum().item()
                train_total += labels.size(0)
            
            # TODO: Set the learning rate (you can use a scheduler instead)
            if (epoch + 1) % 5 == 0:
                optimizer.param_groups[0]['lr'] *= 0.5

            train_acc_list.append(train_correct * 100 / train_total)
            
            # Testing the model
            total   = 0
            correct = 0
            loss    = 0

            model.eval()
            error.eval()
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                    
                prediction = model.forward(images)
                
                loss += error(prediction, labels)

                pred = prediction.data.argmax(1, keepdim=True)
                correct += pred.eq(labels.data.view_as(pred)).sum()
            
                total += images.size(0)
            
            loss /= total
            accuracy = correct * 100 / total
            loss_list.append(loss.item())
            accuracy_list.append(accuracy)

            if accuracy > highestAcc:
                highestAcc = accuracy
                torch.save(obj = model.state_dict(), f = "models/"+args.filename+".pt")

            print("Epoch: {}, Loss: {}, Accuracy: {}%".format(epoch, loss.data, accuracy))

        plt.figure()
        plt.plot(train_acc_list, label="Train")
        plt.plot([a.item() for a in accuracy_list], label = "Validation")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy (%)")
        plt.legend()
        plt.savefig("models/" + args.filename + "_acc.png")

        #brevitas onnx export
        model.load_state_dict(torch.load("models/"+args.filename+".pt", map_location=torch.device('cpu')))
        input_tensor = torch.randn(1, 1, 1, 490)
        bo.export_qonnx(model, input_tensor, "models/"+args.filename+'.onnx')
    else:
        # Testing the model
        total   = 0
        correct = 0
        loss    = 0
        loss_list = []
        accuracy_list = []
        model.load_state_dict(torch.load("models/"+args.filename+".pt", map_location=device))
        model.eval()
        error.eval()
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            
            prediction = model.forward(images)
            
            loss += error(prediction, labels)

            pred = prediction.data.argmax(1, keepdim=True)
            correct += pred.eq(labels.data.view_as(pred)).sum()
        
            total += images.size(0)

        loss /= total
        accuracy = correct * 100 / total
        accuracy_list.append(accuracy)
        print("Loss: {}, Accuracy: {}%".format(loss.data, accuracy))
