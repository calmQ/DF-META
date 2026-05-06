# DF-META

This repository contains the implementation of the paper [Instance-wise Adaptive Scheduling via Derivative-Free Meta-Learning](https://openreview.net/forum?id=XcCqRcHzJ3). *International Conference on Learning Representations (ICLR)*, 2026.

### Paper
```
@inproceedings{qinginstance,
  title={Instance-wise Adaptive Scheduling via Derivative-Free Meta-Learning},
  author={Qing, Hefang and Zhang, Miao and Wu, Yaoxin and Huang, Weinan and Yang, Jianhao and Song, Wen and Wang, Gang},
  booktitle={International Conference on Learning Representations},
  year={2026}
}
```

## Installation

- python $=$ 3.10.18
- numpy $=$ 1.26.4
- pandas $=$ 2.3.3
- pytorch $=$ 2.5.0
- tqdm $=$ 4.67.1

## Get Started

### train
```python
cd ./df_meta

python train.py 	--n_j 10		     # number of jobs for training/validation instances
		        --n_m 5			     # number of machines for training/validation instances
    			--data_source SD2	     # data source (SD1 / SD2)
        		--pop_size 100               # population size for evolution strategies
        		--sigma 0.2                  # perturbation std
                        --train_mode False            # whether the inner loop simulates the sampling strategy during training
```
### test
```python
cd ./df_meta

python fine_tune.py 	--data_source SD2	     # source of testing instances
			--model_source SD2	     # source of instances that the model trained on 
    			--test_data 10x5+mix	     # instance name for testing
        	        --test_model 10x5+mix_metag  # model name for testing
            		--test_mode False            # whether using the sampling strategy
                	--sample_times 100           # set the number of sampling times
```
### EAS
```python
cd ./eas

python eas_tune.py 	--data_source SD2	     # source of testing instances
			--model_source SD2	     # source of instances that the model trained on 
    			--test_data 10x5+mix	     # instance name for testing
        	        --test_model 10x5+mix        # model name for testing
            		--test_mode False            # whether using the sampling strategy
                	--sample_times 100           # set the number of sampling times
```
### AS
```python
cd ./active_search

python as_tune.py 	--data_source SD2	     # source of testing instances
			--model_source SD2	     # source of instances that the model trained on 
    			--test_data 10x5+mix	     # instance name for testing
        	        --test_model 10x5+mix        # model name for testing
            		--test_mode False            # whether using the sampling strategy
                	--sample_times 100           # set the number of sampling times
```
## Reference

- https://github.com/songwenas12/fjsp-drl/
- https://github.com/wrqccc/FJSP-DRL
- https://github.com/ahottung/EAS


## Acknowledgements

This work builds upon the official implementation of [DANIEL](https://github.com/wrqccc/FJSP-DRL) provided by the authors. The pretrained DANIEL models released by the authors were adopted for baseline testing and comparison.