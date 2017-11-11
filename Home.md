

Google Drive Link of Video: [Google Drive Public Link of Video](https://drive.google.com/open?id=1GCJG7UnXxZVy8cj5-rcRycXuh7h09xOe  )

### School of Computer Science and Engineering


# PARALLELIZATION OF BATCH GRADIENT DESCENT ON MULTI-CORE MACHINES
## A project submitted in partial fulfillment of the requirements for the degree of Bachelor of Technology (CSE)

### By


 Devesh Khare (15BCE0028), Ravi Kumar (15BCE0338), Ayan Mukherjee (15BCE0784), Shashwat Sinha (15BCE0798)




### Course Instructor:  Prof. Manoov R,  Assistant Professor (Senior)






November-2017





**UNDERTAKING**

This is to declare that the project entitled “PARALLELIZATION OF BATCH GRADIENT DESCENT ON MULTI-CORE MACHINES” is an original work done by undersigned, in partial fulfillment of the requirements for the degree “Bachelor of Technology in Computer Science and Engineering at School of Computer Sconce and Engineering, VIT University.

All the analysis, design and system development have been accomplished by the undersigned. Moreover, this project has not been submitted to any other college or university.










Devesh Khare

Ravi Kumar

Shashwat Sinha

Ayan Mukherjee



**ABSTRACT**

Gradient descent is a first-order iterative optimization algorithm for finding the minimum of a function. To find a local minimum of a function using gradient descent, one takes steps proportional to the negative of the gradient (or of the approximate gradient) of the function at the current point. In our project we first take a look at applying gradient descent to a complete batch of tabular data containing features and class in a CSV file to predict the regression line i.e. the relation between the predicted class of any example and its features. In our serial implementation of batch gradient descent, the whole batch is taken for processing at a time in single operations and the line I updated. For our project, we try to a ‘parallel’ and faster version of gradient descent for this operation by dividing the whole batch of data into ‘mini-batches’, performing gradient descent individually on them and finally combining their results to get our final result for updating the regression line. For parallel performance of gradient descent on mini-batches, distributed computing has been used by setting up a Hadoop cluster and using Map-Reduce to map the mini-batches for gradient descent operation in parallel and finally get the results on the main computer (server). Finally we take a look at comparing both the serial as well as parallel implementations on a performance and timing basis. 

Keywords: Mini-batch gradient descent, linear regression, distributed computing, Hadoop, Map-Reduce


 
**1.	Introduction**

1.1 Background: 

Finding the batch gradient descent is a computationally heavy task. Especially, when performed over a large data set. Moreover, this is just an example of a class of tasks which are computationally resource demanding on the computer. One, of the possible solution is to make more powerful a single computer. But this method is not very economical, as making a single core more powerful to the extent of two single cores, costs more than the cost of two single core manufactured individually. Second, method could be to increase the number of cores on the processors, this setup generates a lot of heat which is difficult to manage and needs expensive cooling system. So, the most economical solution is to use a large cluster of the individually less powerful nodes. Such a mechanism is provided by the Hadoop framework which enables the use of many nodes to form a large cluster. But the problem with such a cluster is that it only supports the use of java. We aim to develop a solution which reduces the time taken for this task by parallelizing the task across various nodes in python paradigm. As python provides great power and flexibility.

1.2 Problem Statement: 

The problem that we are trying to solve here is parallelization of the batch gradient descent algorithm in python paradigm across multiple nodes. This will provide a pathway for all the similar resource intensive tasks. Moreover, this method will provide a way to improve the efficiency by distributing the workload across different processors.


**2. Overview and Planning**

2.1 Proposed System Overview

Our aim is to implement Gradient descent algorithm which  is a first-order iterative optimization algorithm for finding the minimum of a function. we first take a look at applying gradient descent to a complete batch of tabular data containing features and class in a CSV file to predict the regression line i.e. the relation between the predicted class of any example and its features. To implement this we are using MapReduce algorithm. MapReduce is a programming paradigm that runs in the background of Hadoop to provide scalability and easy data-processing solutions. This tutorial explains the features of MapReduce and how it works to analyze Big Data. MapReduce is a processing technique and a program model for distributed computing based on java. The MapReduce algorithm contains two important tasks, namely Map and Reduce. Map takes a set of data and converts it into another set of data, where individual elements are broken down into tuples (key/value pairs). Secondly, reduce task, which takes the output from a map as an input and combines those data tuples into a smaller set of tuples. As the sequence of the name MapReduce implies, the reduce task is always performed after the map job.
The major advantage of MapReduce is that it is easy to scale data processing over multiple computing nodes. Under the MapReduce model, the data processing primitives are called mappers and reducers. Decomposing a data processing application into mappers and reducers is sometimes nontrivial. But, once we write an application in the MapReduce form, scaling the application to run over hundreds, thousands, or even tens of thousands of machines in a cluster is merely a configuration change. This simple scalability is what has attracted many programmers to use the MapReduce model.
Generally MapReduce paradigm is based on sending the computer to where the data resides!.MapReduce program executes in three stages, namely map stage, shuffle stage, and reduce stage.
o	Map stage : The map or mapper’s job is to process the input data. Generally the input data is in the form of file or directory and is stored in the Hadoop file system (HDFS). The input file is passed to the mapper function line by line. The mapper processes the data and creates several small chunks of data. 
o	Reduce stage : This stage is the combination of the Shuffle stage and the Reduce stage. The Reducer’s job is to process the data that comes from the mapper. After processing, it produces a new set of output, which will be stored in the HDFS.
•	During a MapReduce job, Hadoop sends the Map and Reduce tasks to the appropriate servers in the cluster.
•	The framework manages all the details of data-passing such as issuing tasks, verifying task completion, and copying data around the cluster between the nodes.
•	Most of the computing takes place on nodes with data on local disks that reduces the network traffic.
•	After completion of the given tasks, the cluster collects and reduces the data to form an appropriate result, and sends it back to the Hadoop server.
 
 
2.2 Challenges:

There are two major challenges in this project. The first being bringing parallelization at the processor level that is using multiple cores of the processor. This may enable full utilization of a single core of a machine. Second, one is setting up of Hadoop cluster. It is a highly technical task as there is no GUI based tool for the installation of Hadoop on ubnutu. Building packages to defining directory, setting up of the environment variables and finally, configuring the XML files. Lastly, creation of a mapper and reducer task in Hadoop for our python program.

2.3 Hardware Requirements:

We need at least two systems running on the Ubuntu 14.04 or later, having at least 8 GB of RAM and i5 processor. This should also have Ethernet port or WiFi card, although Ethernet port is more preferred.

2.4 Software Requirements:

For the development and deployment of the web site, the software that were used are:
i.	Python3
ii.	Numpy Library (of Python)
iii.	Panda Library (of Python)
iv.	Hadoop Framework (2.7.4)
v.	JDK(1.8.0_151)
vi.	Apache Server
vii.	SSH server

**3.Code and Output Screenshot**

SERIAL CODE:
```

import pandas as pd
import numpy as np
import sys
import time
def gradient_descent(X, y, theta, alpha, iterations):
    for iteration in range(iterations):
        gradient = (X.transpose())*((X*theta)-y)
        theta = theta - alpha*gradient/X.shape[0]
        print("Iteration: ",iteration+1," Line: ",float(theta[0])," + ",float(theta[1]),"x                           \r",end='\r')
    print("\n")
    return theta

data = pd.read_csv('ex1data1.txt', names = ['x', 'y'])
X_df = pd.DataFrame(data.x)
y_df = pd.DataFrame(data.y)
iterations = 1500
alpha = 0.01
X = np.c_[np.ones((X_df.shape[0],1)),np.matrix(X_df)]
y = np.matrix(y_df)
theta = np.matrix(np.zeros((2,1)))
time1=time.time()
t = gradient_descent(X,y,theta,alpha, iterations)
time2=time.time()-time1
print("Time taken in serial implementation: ",time2*1000," ms")
print(t)
```

Parallel Code:

```
import pandas as pd
import numpy as np
import time
import sys
from multiprocessing import Pool
def gradient(a):
	x=a[0]
	y=a[1]
	theta=a[2]
	return x.T*(x*theta-y)
def batch_generator(X,y,batch_size):
    	for i in np.arange(0, X.shape[0], batch_size):
         yield [X[i:i + batch_size,:], y[i:i + batch_size,:]]
def batch_g_d(X, y, alpha, iterations,batch_size,p):    
	theta = np.matrix(np.zeros((X.shape[1],1)))
	batches=[[xi,yi] for [xi,yi] in batch_generator(X,y,batch_size)]    
	for iteration in range(iterations):                    
		s = np.matrix(np.zeros((X.shape[1],1)))        
		r = p.map(gradient,[[i[0],i[1],theta] for i in batches])
		for i in r:
			s=s+i
		theta = theta - (alpha*s)/X.shape[0]
		print("Iteration: ",iteration+1," Line: ",float(theta[0])," + ",float(theta[1]),"x              \r", end='\r')
	print("\n")    
	return theta
if __name__ == '__main__':
	p = Pool(4)
	data = pd.read_csv('ex1data1.txt', names = ['x', 'y'])
	X_df = pd.DataFrame(data.x)
	y_df = pd.DataFrame(data.y)
	iterations = 1500
	alpha = 0.01
	X = np.c_[np.ones((X_df.shape[0],1)),np.matrix(X_df)]
	y = np.matrix(y_df)
	batch_size = 32
	time1=time.time()
	t=batch_g_d(X,y,alpha,iterations,batch_size,p)
	time3=time.time()-time1
	print("Time taken in parallel implementation: ",time3*1000," ms")
	print(t)

```

**OUTPUT SCREENSHOT:**

Serial Execution of the Program: 
https://drive.google.com/file/d/1DRiwP_tX8yCN6UHHVeDv0gajpvNI2upQ/view?usp=sharing
 
Initialization of Hadoop: 
https://drive.google.com/file/d/1Wuf3aL1mRF492L0n22TF8SvRVifDRAfI/view?usp=sharing

Execution of parallel code inside Hadoop framework: 
https://drive.google.com/file/d/1QYWbzrvbqZyRhxSwtlRozmguL3EqEUAT/view?usp=sharing
 

**4. Conclusion and Future Work**

4.1 Conclusion:

After successful implementation of the project we can conclude that, writing a program that is to be scheduled by the OS, is quite easy, and apart from programming requires no special skills. But when the task is to utilize all the possible cores of a processor task, is a challenging one but made easy by the use of libraries such as openmp and mpi. But when the task is to distribute it over different systems, it becomes even more challenging. The main challenge here is to setup of environment. Even after that the problem is to write a mapper and reducer with respect to a specific task. But when all these task are combined it leads to parallelization of task to such an extent that the results have well marked difference.
Time taken in serial execution is : 1902.49 ms
Time taken in parallel execution is : 1160.54 ms
This is equivalent to increase in efficiency of system by 1.63 times. If the task is even larger or data set is in GBs, then this speedup would be even more.

4.2 Future Work:

In future this work can be extended to use GPUs in parallelization of task. GPUs are extremely efficient when it comes to calculation of same type of mathematical functions for a large number of iterations. When calculating the hashes, normal AMD GPUs can bring a speed from 1700 outputs/sec in i5 processor to 22,000 output/sec. Whereas NVidia can speed it uptil 2,00,00 output/sec. If the same capacity could be extended to our project then it would be extremely powerful cluster. 

**5. References**

• Abhay B. Rathod et al, International Journal of Computer Science and Mobile Computing, Vol.3 Issue.5, May- 2014, pg. 815-820

• https://www.academia.edu/7170366/SERIAL_COMPUTING_vs._PARALLEL_COMPUTING_A_COMPARATIVE_STUDY_USING_MATLAB_?auto=download

• https://www.techwalla.com/articles/advantages-disadvantages-of-dual-core-processors

• http://web.eecs.umich.edu/~qstout/parallel.html

• http://hadoop.apache.org/

• http://www.michael-noll.com/tutorials/running-hadoop-on-ubuntu-linux-multi-node-cluster/



