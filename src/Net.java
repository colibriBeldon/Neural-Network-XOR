import java.util.ArrayList;


public class Net
{


    double recentErrorAverage;
    double recentErrorAverageSmoothingFactor;
    private ArrayList<ArrayList<Neuron>> layers = new ArrayList<>();

    Net (ArrayList<Integer> topology) {

    int numLayers = topology.size();

    //Layers
    for (int layerNum=0; layerNum<numLayers;layerNum++){

        layers.add(new ArrayList<>());

        int numOutputs = (layerNum == (numLayers-1))? 0 : topology.get(layerNum+1) ;// Number of outputs for each neuron in this specific layer
        System.out.println(numOutputs);
        for (int neuronSum=0;neuronSum<=topology.get(layerNum);neuronSum++){// add neurons and bias to the layer

            Neuron neuron = new Neuron(numOutputs, neuronSum);
            layers.get(layerNum).add(neuron); // GiveOutputs

        }// loop neuronSum END
        //Force the bias Neuron to be 1. on every layer
        layers.get(layerNum).get(layers.get(layerNum).size()-1).SetOutputVal(1.0);
    }// loop layerNUM END
    }




    void getResults(ArrayList<Double> resultVals){
    // Clear the array
    resultVals.clear();

    // GetTheOutPut Layer (Last layer)
    for (int n = 0; n< layers.get(layers.size()-1).size(); n++){
        resultVals.add(layers.get(layers.size()-1).get(n).GetOutputVal());
    }//n loop END
}// getResult END

    void backProp(ArrayList<Double> targetVals){//Define the Function

    // Calculate Overal NET ERROR

    ArrayList<Neuron> outputLayer = layers.get(layers.size()-1);// The OutputLayer
        double error = 0.0;

    for (int n=0; n< outputLayer.size()-1;n++){//Cycle thrue all the neurons
        double delta = targetVals.get(n)- outputLayer.get(n).GetOutputVal();
        error += delta * delta;
    }//End n Loop

    error /= outputLayer.size();// Divide
    error = Math.sqrt(error);// Square
    // implement a recent average gradients
    recentErrorAverage =
            (recentErrorAverage * recentErrorAverageSmoothingFactor + error)
                    /(recentErrorAverageSmoothingFactor + 1.0);

    // Calculate Output Layer Gradient
    for (int n=0; n<outputLayer.size()-1; n++){// Define the Function
        outputLayer.get(n).calcOutputGradients(targetVals.get(n));
    }// n loop end

    //Calculate Gradients On The Hidden Layers
    for (int layerNum = layers.size()-2; layerNum>0; layerNum--){//Define the Function
        ArrayList<Neuron> hiddenLayer = layers.get(layerNum);
        ArrayList <Neuron> nextLayer = layers.get(layerNum+1);

        for (int n=0; n<hiddenLayer.size();n++){
            hiddenLayer.get(n).calcHiddenGradients(nextLayer);
        }//n loop END
    }//layerNum loop END



    //For All Layers form the output layer to the hidden layer
    //Update Connection weights
    for (int layerNum = layers.size()-1; layerNum>0; layerNum--){

        ArrayList<Neuron> layer = layers.get(layerNum);
        ArrayList<Neuron> prevLayer = layers.get(layerNum-1);

        for (int n=0; n<(layer.size()-1);n++){
            layer.get(n).updateInputWeights(prevLayer);

        }// n loop END
    }//layerNum loop END


}


    void feedForward(ArrayList<Double> inputVals){

    for (int i=0;i< inputVals.size();i++){// give input values to input neurons

        layers.get(0).get(i).SetOutputVal(inputVals.get(i));

    }// give inputs end

    // Forward propogation
    for (int layerNum = 1; layerNum< layers.size(); layerNum++){//Feed forward Layer (We start at 1 becouse the 0 layer is the input layer of the whole network)
        ArrayList<Neuron> prevLayer = layers.get(layerNum-1);// reference to the previous layer
        for (int n = 0; n< layers.get(layerNum).size()-1; n++){ //Feed Forward Neuron
            layers.get(layerNum).get(n).feedForward(prevLayer);


        }// Feed Forward Neuron END
    }//Feed Forward Layer END


}// End of NET::feedForward


};// class NET End