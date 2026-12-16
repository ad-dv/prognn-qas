#!/usr/bin/env python
# -*- coding: utf-8 -*-
import os
import random
import shutil
from pprint import pformat

from tqdm import auto, tqdm

import torch
import torch.multiprocessing as mp

from model.pnn import PNN
from model.test import test
from model.train import train
from model.optimizer import GlobalAdam

from common.qenv import create_env
from common.params import Parameters

from pnn.src.common.utils import seed_everything

if __name__ == "__main__":
    # need to use spawn method
    # otherwise would be super slow on linux server
    # since the default method is fork

    mp.set_start_method('spawn')
    os.environ['OMP_NUM_THREADS'] = '1'
    #os.environ['CUDA_VISIBLE_DEVICES'] = ''

    opt = Parameters()

    for current_seed in [1, 42, 120, 500, 980]:

        # load parameters
        opt.seed = current_seed
        seed_everything(opt.seed)

        if opt.log_path.exists() and opt.log_path.is_dir():
            shutil.rmtree(opt.log_path)
        opt.log_path.mkdir(parents=True)
        if not opt.save_path.is_dir():
            opt.save_path.mkdir(parents=True)

        # for evaluation use
        allenvs = create_env(opt)
        #print('allenvs: ', allenvs)
        # keep track of current column
        current = mp.Value('i', 0)
        barrier = mp.Barrier(opt.nprocesses)
        gmodel = PNN(opt, allenvs, current)

        file_name = "pnn_ncolumns_" + str(opt.ncolumns)

        gmodel.share_memory()
        if opt.load:
            file = opt.save_path / file_name
            if file.exists() and file.is_file():
                gmodel.load_state_dict(torch.load(file))

        auto.tqdm.write(f"{pformat(vars(opt), indent=2)}")

        optimizer = GlobalAdam(gmodel.parameters(), lr=opt.lr)


        processes = []

        for pid in range(opt.nprocesses):
            process = mp.Process(target=train,
                                args=(pid, opt, current, barrier, gmodel, optimizer))
            process.start()
            processes.append(process)

        process = mp.Process(target=test, args=(opt.nprocesses, opt, current, gmodel))
        process.start()
        processes.append(process)

        for process in processes:
            process.join()

    # model_file = opt.save_path / file_name
    # torch.save(gmodel.state_dict(), model_file)