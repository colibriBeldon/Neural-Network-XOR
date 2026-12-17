import java.util.ArrayList;


public class Net
{


    private double m_error;
    double m_recentErrorAverage;
    double m_recentErrorAverage_smoothingFactor;
    private ArrayList<ArrayList<Neuron>> m_layers;

    Net (ArrayList<Integer> topology) {

    int numLayers = topology.size();

    //Layers
    for (int layerNum=0; layerNum<numLayers;layerNum++){


        int numOutputs = (layerNum == (numLayers-1))? 0 : topology.get(layerNum+1) ;// Number of outputs for each neuron in this specific layer
        System.out.println(numOutputs);
        for (int neuronSum=0;neuronSum<=topology.get(layerNum);neuronSum++){// add neurons and bias to the layer

            Neuron neuron = new Neuron(numOutputs, neuronSum);
            m_layers.get(layerNum).add(neuron); // GiveOutputs

        }// loop neuronSum END
        //Force the bias Neuron to be 1. on every layer
        m_layers.get(layerNum).get(m_layers.get(layerNum).size()-1).SetOutputVal(1.0);
    }// loop layerNUM END
    }




    void getResults(ArrayList<Double> resultVals){
    // Clear the array
    resultVals.clear();

    // GetTheOutPut Layer (Last layer)
    for (int n=0;n<m_layers.get(m_layers.size()-1).size();n++){
        resultVals.set(n, m_layers.get(m_layers.size()-1).get(n).GetOutputVal());
    }//n loop END
}// getResult END

    void backProp(ArrayList<Double> targetVals){//Define the Function

    // Calculate Overal NET ERROR

    ArrayList<Neuron> outputLayer = m_layers.get(m_layers.size()-1);// The OutputLayer
    m_error = 0.0;

    for (int n=0; n< outputLayer.size()-1;n++){//Cycle thrue all the neurons
        double delta = targetVals.get(n)- outputLayer.get(n).GetOutputVal();
        m_error += delta * delta;
    }//End n Loop

    m_error /= outputLayer.size();// Divide
    m_error = Math.sqrt(m_error);// Square
    // implement a recent average gradients
    m_recentErrorAverage =
            (m_recentErrorAverage * m_recentErrorAverage_smoothingFactor + m_error)
                    /(m_recentErrorAverage_smoothingFactor + 1.0);

    // Calculate Output Layer Gradient
    for (int n=0; n<outputLayer.size()-1; n++){// Define the Function
        outputLayer.get(n).calcOutputGradients(targetVals.get(n));
    }// n loop end

    //Calculate Gradients On The Hidden Layers
    for (int layerNum = m_layers.size()-2; layerNum>0;layerNum--){//Define the Function
        ArrayList<Neuron> hiddenLayer = m_layers.get(layerNum);
        ArrayList <Neuron> nextLayer = m_layers.get(layerNum+1);

        for (int n=0; n<hiddenLayer.size();n++){
            hiddenLayer.get(n).calcHiddenGradients(nextLayer);
        }//n loop END
    }//layerNum loop END



    //For All Layers form the output layer to the hidden layer
    //Update Connection weights
    for (int layerNum=m_layers.size()-1;layerNum>0;layerNum--){

        ArrayList<Neuron> layer = m_layers.get(layerNum);
        ArrayList<Neuron> prevLayer =m_layers.get(layerNum-1);

        for (int n=0; n<(layer.size()-1);n++){
            layer.get(n).updateInputWeights(prevLayer);

        }// n loop END
    }//layerNum loop END


}


    void feedForward(ArrayList<Double> inputVals){

    for (int i=0;i< inputVals.size();i++){// give input values to input neurons

        m_layers.get(0).get(i).SetOutputVal(inputVals.get(i));

    }// give inputs end

    // Forward propogation
    for (int layerNum=1;layerNum<m_layers.size();layerNum++){//Feed forward Layer (We start at 1 becouse the 0 layer is the input layer of the whole network)
        ArrayList<Neuron> prevLayer = m_layers.get(layerNum-1);// reference to the previous layer
        for (int n=0;n< m_layers.get(layerNum).size();n++){ //Feed Forward Neuron
            m_layers.get(layerNum).get(n).feedForward(prevLayer);


        }// Feed Forward Neuron END
    }//Feed Forward Layer END


}// End of NET::feedForward


};// class NET End