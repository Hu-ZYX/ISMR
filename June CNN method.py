import xarray as xr
import numpy as np
import pandas as pd
import torch 
import torch.nn as nn
import os
import time
from torch.utils.data import Dataset, DataLoader
import scipy.stats as sps
import math
import matplotlib.pyplot as plt
import copy
import random

class MyDataset(Dataset):
    def __init__(self, type):
        
        # 读取6月降水数据
        # 读取IITM 6月降水数据
        file_path = r"C:\Users\lenovo\Desktop\0519\IITM数据.xlsx"
        df = pd.read_excel(file_path, sheet_name="all")
        june = df.loc[(df["year"] >= 1979) & (df["year"] <= 2024)].sort_values("year")["june"]
        ydata_raw = june.to_numpy(dtype=np.float64)

        # 使用1979–2012年训练期的均值和标准差
        y_mean = np.mean(ydata_raw[:34])
        y_std = np.std(ydata_raw[:34])
        self.ydata = (ydata_raw - y_mean) / y_std

        
        print(f"读取6月降水数据:")
        print(f"  原始范围: {ydata_raw.min():.2f} - {ydata_raw.max():.2f} mm")
        print(f"  标准化后: {self.ydata.min():.2f} - {self.ydata.max():.2f}")

        target_lat = np.arange(-30, 91, 1)
        target_lon = np.arange(0, 360, 1)
        
        months_to_use = [1, 2, 3, 4, 5]  # 使用2-5月数据
        
        if type == 'train_cmip':
            
            tos_dir = r"D:\yan1\data\AI\CMIP\tos025"
            tas_dir = r"D:\yan1\data\AI\CMIP\tas025"
            psl_dir = r"D:\yan1\data\AI\CMIP\psl025"
            
            tos_files = sorted(os.listdir(tos_dir))
            tas_files = sorted(os.listdir(tas_dir))
            psl_files = sorted(os.listdir(psl_dir))
            
            print(f"  使用 {len(tos_files)} 个CMIP模式")
            
            self.sst_all = None
            self.t2m_all = None
            self.psl_all = None
            
            for i in range(len(tos_files)):
                print(f"  处理模式 {i+1}/{len(tos_files)}")
                
                # SST
                sst_file = xr.open_dataset(os.path.join(tos_dir, tos_files[i]))
                sst_singlefile = sst_file['tos'].sel(lat=slice(-30, 90), lon=slice(0, 360))
                sst_singlefile = sst_singlefile.interp(lat=target_lat, lon=target_lon, method='linear').fillna(0)
                sst_singlefile = sst_singlefile.loc[(sst_singlefile.time.dt.year >= 1979) & 
                                                   (sst_singlefile.time.dt.year <= 2012), :, :]
                sst_singlefile = sst_singlefile.loc[sst_singlefile.time.dt.month.isin(months_to_use)]
                
                # 计算异常值
                sst_clim = sst_singlefile.groupby('time.month').mean('time')
                sst_anom = sst_singlefile.groupby('time.month') - sst_clim
                
                if self.sst_all is None:
                    self.sst_all = sst_anom
                else:
                    self.sst_all = xr.concat([self.sst_all, sst_anom], dim='time')
                
                # T2M
                t2m_file = xr.open_dataset(os.path.join(tas_dir, tas_files[i]))
                t2m_singlefile = t2m_file['tas'].sel(lat=slice(-30, 90), lon=slice(0, 360))
                t2m_singlefile = t2m_singlefile.interp(lat=target_lat, lon=target_lon, method='linear').fillna(0)
                t2m_singlefile = t2m_singlefile.loc[(t2m_singlefile.time.dt.year >= 1979) & 
                                                   (t2m_singlefile.time.dt.year <= 2012), :, :]
                t2m_singlefile = t2m_singlefile.loc[t2m_singlefile.time.dt.month.isin(months_to_use)]
                
                # 计算异常值
                t2m_clim = t2m_singlefile.groupby('time.month').mean('time')
                t2m_anom = t2m_singlefile.groupby('time.month') - t2m_clim
                
                if self.t2m_all is None:
                    self.t2m_all = t2m_anom
                else:
                    self.t2m_all = xr.concat([self.t2m_all, t2m_anom], dim='time')
                
                # PSL
                psl_file = xr.open_dataset(os.path.join(psl_dir, psl_files[i]))
                psl_singlefile = psl_file['psl'].sel(lat=slice(-30, 90), lon=slice(0, 360))
                psl_singlefile = psl_singlefile.interp(lat=target_lat, lon=target_lon, method='linear').fillna(0)
                psl_singlefile = psl_singlefile.loc[(psl_singlefile.time.dt.year >= 1979) & 
                                                   (psl_singlefile.time.dt.year <= 2012), :, :]
                psl_singlefile = psl_singlefile.loc[psl_singlefile.time.dt.month.isin(months_to_use)]
                
                # 计算异常值
                psl_clim = psl_singlefile.groupby('time.month').mean('time')
                psl_anom = psl_singlefile.groupby('time.month') - psl_clim
                
                if self.psl_all is None:
                    self.psl_all = psl_anom
                else:
                    self.psl_all = xr.concat([self.psl_all, psl_anom], dim='time')
            
            self.index = list(self.ydata[0:34]) * len(tos_files)
            self.sstdata = self.sst_all
            self.t2mdata = self.t2m_all
            self.psldata = self.psl_all
            self.xtimelen = self.sstdata.shape[0] / 5

        elif type == 'train_obs':
            
            sst_path = r"D:\yan1\data\AI\sst.mnmean_new.nc"
            t2m_path = r"D:\yan1\data\AI\cru_ts4.09.1901.2024.tmp.dat.nc"
            psl_path = r"D:\yan1\data\AI\slp.nc"
            
            # SST
            sst_file = xr.open_dataset(sst_path)
            if sst_file['sst'].lat[0] > sst_file['sst'].lat[-1]:
                self.sstdata = sst_file['sst'].sel(lat=slice(90, -30))
            else:
                self.sstdata = sst_file['sst'].sel(lat=slice(-30, 90))
            
            lon_max = float(self.sstdata.lon.max())
            self.sstdata = self.sstdata.sel(lon=slice(0, min(lon_max, 360)))
            self.sstdata = self.sstdata.interp(lat=target_lat, lon=target_lon, method='linear').fillna(0)
            self.sstdata = self.sstdata.loc[(self.sstdata.time.dt.year >= 1979) & 
                                           (self.sstdata.time.dt.year <= 2012), :, :]
            self.sstdata = self.sstdata.loc[self.sstdata.time.dt.month.isin(months_to_use)]
            
            # 计算SST异常
            sst_clim = self.sstdata.groupby('time.month').mean('time')
            self.sstdata = self.sstdata.groupby('time.month') - sst_clim
            
            # T2M
            t2m_file = xr.open_dataset(t2m_path)
            self.t2mdata = t2m_file['tmp']
            
            if float(self.t2mdata.lon.min()) < 0:
                self.t2mdata = self.t2mdata.assign_coords(lon=(self.t2mdata.lon % 360))
                self.t2mdata = self.t2mdata.sortby('lon')
            
            if self.t2mdata.lat[0] > self.t2mdata.lat[-1]:
                self.t2mdata = self.t2mdata.sel(lat=slice(90, -30))
            else:
                self.t2mdata = self.t2mdata.sel(lat=slice(-30, 90))
                
            self.t2mdata = self.t2mdata.interp(lat=target_lat, lon=target_lon, method='linear').fillna(0)
            self.t2mdata = self.t2mdata.loc[(self.t2mdata.time.dt.year >= 1979) & 
                                           (self.t2mdata.time.dt.year <= 2012), :, :]
            self.t2mdata = self.t2mdata.loc[self.t2mdata.time.dt.month.isin(months_to_use)]
            
            # 计算T2M异常
            t2m_clim = self.t2mdata.groupby('time.month').mean('time')
            self.t2mdata = self.t2mdata.groupby('time.month') - t2m_clim
            
            # PSL
            psl_file = xr.open_dataset(psl_path)
            if psl_file['prmsl'].lat[0] > psl_file['prmsl'].lat[-1]:
                self.psldata = psl_file['prmsl'].sel(lat=slice(90, -30))
            else:
                self.psldata = psl_file['prmsl'].sel(lat=slice(-30, 90))
                
            lon_max = float(self.psldata.lon.max())
            self.psldata = self.psldata.sel(lon=slice(0, min(lon_max, 360)))
            self.psldata = self.psldata.interp(lat=target_lat, lon=target_lon, method='linear').fillna(0)
            self.psldata = self.psldata.loc[(self.psldata.time.dt.year >= 1979) & 
                                           (self.psldata.time.dt.year <= 2012), :, :]
            self.psldata = self.psldata.loc[self.psldata.time.dt.month.isin(months_to_use)]
            
            # 计算PSL异常
            psl_clim = self.psldata.groupby('time.month').mean('time')
            self.psldata = self.psldata.groupby('time.month') - psl_clim
            
            self.index = self.ydata[0:34]
            self.xtimelen = self.sstdata.shape[0] / 5

        elif type == 'test':
            
            sst_path = r"D:\yan1\data\AI\sst.mnmean_new.nc"
            t2m_path = r"D:\yan1\data\AI\cru_ts4.09.1901.2024.tmp.dat.nc"
            psl_path = r"D:\yan1\data\AI\slp.nc"
            
            # SST - 使用训练期的气候态
            sst_file = xr.open_dataset(sst_path)
            if sst_file['sst'].lat[0] > sst_file['sst'].lat[-1]:
                self.sstdata = sst_file['sst'].sel(lat=slice(90, -30))
            else:
                self.sstdata = sst_file['sst'].sel(lat=slice(-30, 90))
                
            lon_max = float(self.sstdata.lon.max())
            self.sstdata = self.sstdata.sel(lon=slice(0, min(lon_max, 360)))
            self.sstdata = self.sstdata.interp(lat=target_lat, lon=target_lon, method='linear').fillna(0)
            
            # 使用训练期计算气候态
            sst_train = self.sstdata.loc[(self.sstdata.time.dt.year >= 1979) & 
                                        (self.sstdata.time.dt.year <= 2012), :, :]
            sst_train = sst_train.loc[sst_train.time.dt.month.isin(months_to_use)]
            sst_clim = sst_train.groupby('time.month').mean('time')
            
            self.sstdata = self.sstdata.loc[(self.sstdata.time.dt.year >= 2013) & 
                                           (self.sstdata.time.dt.year <= 2024), :, :]
            self.sstdata = self.sstdata.loc[self.sstdata.time.dt.month.isin(months_to_use)]
            self.sstdata = self.sstdata.groupby('time.month') - sst_clim
            
            # T2M
            t2m_file = xr.open_dataset(t2m_path)
            self.t2mdata = t2m_file['tmp']
            
            if float(self.t2mdata.lon.min()) < 0:
                self.t2mdata = self.t2mdata.assign_coords(lon=(self.t2mdata.lon % 360))
                self.t2mdata = self.t2mdata.sortby('lon')
            
            if self.t2mdata.lat[0] > self.t2mdata.lat[-1]:
                self.t2mdata = self.t2mdata.sel(lat=slice(90, -30))
            else:
                self.t2mdata = self.t2mdata.sel(lat=slice(-30, 90))
                
            self.t2mdata = self.t2mdata.interp(lat=target_lat, lon=target_lon, method='linear').fillna(0)
            
            t2m_train = self.t2mdata.loc[(self.t2mdata.time.dt.year >= 1979) & 
                                        (self.t2mdata.time.dt.year <= 2012), :, :]
            t2m_train = t2m_train.loc[t2m_train.time.dt.month.isin(months_to_use)]
            t2m_clim = t2m_train.groupby('time.month').mean('time')
            
            self.t2mdata = self.t2mdata.loc[(self.t2mdata.time.dt.year >= 2013) & 
                                           (self.t2mdata.time.dt.year <= 2024), :, :]
            self.t2mdata = self.t2mdata.loc[self.t2mdata.time.dt.month.isin(months_to_use)]
            self.t2mdata = self.t2mdata.groupby('time.month') - t2m_clim
            
            # PSL
            psl_file = xr.open_dataset(psl_path)
            if psl_file['prmsl'].lat[0] > psl_file['prmsl'].lat[-1]:
                self.psldata = psl_file['prmsl'].sel(lat=slice(90, -30))
            else:
                self.psldata = psl_file['prmsl'].sel(lat=slice(-30, 90))
                
            lon_max = float(self.psldata.lon.max())
            self.psldata = self.psldata.sel(lon=slice(0, min(lon_max, 360)))
            self.psldata = self.psldata.interp(lat=target_lat, lon=target_lon, method='linear').fillna(0)
            
            psl_train = self.psldata.loc[(self.psldata.time.dt.year >= 1979) & 
                                        (self.psldata.time.dt.year <= 2012), :, :]
            psl_train = psl_train.loc[psl_train.time.dt.month.isin(months_to_use)]
            psl_clim = psl_train.groupby('time.month').mean('time')
            
            self.psldata = self.psldata.loc[(self.psldata.time.dt.year >= 2013) & 
                                           (self.psldata.time.dt.year <= 2024), :, :]
            self.psldata = self.psldata.loc[self.psldata.time.dt.month.isin(months_to_use)]
            self.psldata = self.psldata.groupby('time.month') - psl_clim
            
            self.index = self.ydata[34:46]
            self.xtimelen = self.psldata.shape[0] / 4

        print(f"数据集: {type}")
        print(f"样本数: {int(self.xtimelen)}")
        print(f"SST异常范围: [{self.sstdata.min().item():.2f}, {self.sstdata.max().item():.2f}]")

    def __getitem__(self, index):
        DataX_sst = np.array(self.sstdata[(5*index):(5*index)+5, :, :])
        DataX_t2m = np.array(self.t2mdata[(5*index):(5*index)+5, :, :])
        DataX_psl = np.array(self.psldata[(5*index):(5*index)+5, :, :])
        
        DataX = np.concatenate([DataX_sst, DataX_t2m, DataX_psl], axis=0)
        DataX = torch.tensor(DataX, dtype=torch.float32)
        DataY = np.array(self.index[index])
        DataY = torch.tensor(DataY, dtype=torch.float32)
        return DataX, DataY
    
    def __len__(self):
        return int(self.xtimelen)

# 改进的CNN模型（添加Dropout）
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.layer1 = nn.Sequential(
            nn.Conv2d(15, 32, kernel_size=(4,8), stride=1, padding="same"),
            nn.BatchNorm2d(32),
            nn.Tanh(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.1))  # 添加Dropout
        self.layer2 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=(4,2), stride=1, padding="same"),
            nn.BatchNorm2d(32),
            nn.Tanh(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.1))  # 添加Dropout
        self.layer3 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=(4,2), stride=1, padding="same"),
            nn.BatchNorm2d(32),
            nn.Tanh(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.1))  # 添加Dropout
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32*15*45, 30),
            nn.Dropout(0.3),  # 添加Dropout
            nn.Linear(30, 1)
        )

    def forward(self, x):
        out = self.layer1(x)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.fc(out)
        return out

# 带早停的训练函数
def train_with_early_stopping(model, trainloader, testloader, optim, scheduler, max_epochs, loss_fn, device, patience=15):
    """
    训练模型，当验证loss不再下降时早停
    """
    model.to(device)
    loss_fn.to(device)
    
    best_test_loss = float('inf')
    best_model_wts = copy.deepcopy(model.state_dict())
    best_epoch = 0
    no_improve_count = 0
    
    train_losses = []
    test_losses = []
    
    print("\n开始训练（带早停机制）...")
    print("-" * 60)
    
    start_time = time.time()
    
    for epoch in range(max_epochs):
        # ========== 训练阶段 ==========
        model.train()
        train_loss_sum = 0
        train_batches = 0
        
        for batch_x, batch_y in trainloader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            
            # 前向传播
            output = model(batch_x)
            loss = loss_fn(output.reshape(len(batch_y)), batch_y)
            
            # 反向传播
            optim.zero_grad()
            loss.backward()
            
            # 梯度裁剪（防止梯度爆炸）
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optim.step()
            
            train_loss_sum += loss.item()
            train_batches += 1
        
        avg_train_loss = train_loss_sum / train_batches
        train_losses.append(avg_train_loss)
        
        # ========== 验证阶段 ==========
        model.eval()
        test_loss_sum = 0
        test_batches = 0
        
        with torch.no_grad():
            for batch_x, batch_y in testloader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                
                output = model(batch_x)
                loss = loss_fn(output.reshape(len(batch_y)), batch_y)
                
                test_loss_sum += loss.item()
                test_batches += 1
        
        avg_test_loss = test_loss_sum / test_batches
        test_losses.append(avg_test_loss)
        
        # 学习率调整
        scheduler.step(avg_test_loss)
        current_lr = optim.param_groups[0]['lr']
        
        # 打印进度
        elapsed_time = time.time() - start_time
        print(f"Epoch {epoch+1:3d}/{max_epochs}: Train Loss={avg_train_loss:6.4f}, "
              f"Test Loss={avg_test_loss:6.4f}, LR={current_lr:.6f}, Time={elapsed_time:.0f}s")
        
        # ========== 早停检查 ==========
        if avg_test_loss < best_test_loss:
            best_test_loss = avg_test_loss
            best_model_wts = copy.deepcopy(model.state_dict())
            best_epoch = epoch + 1
            no_improve_count = 0
            print(f"  ✓ 新的最佳模型！Test Loss: {best_test_loss:.4f}")
        else:
            no_improve_count += 1
            
        # 早停条件1：连续patience轮没有改善
        if no_improve_count >= patience:
            print("\n" + "="*60)
            print(f"早停触发！连续{patience}轮验证loss没有改善")
            print(f"最佳模型来自第{best_epoch}轮，Test Loss={best_test_loss:.4f}")
            print("="*60)
            break
        
        # 早停条件2：检测到严重过拟合
        if epoch > 20:  # 至少训练20轮
            if avg_train_loss < 0.1 and avg_test_loss > best_test_loss * 1.5:
                print("\n" + "="*60)
                print("检测到严重过拟合！停止训练")
                print(f"最佳模型来自第{best_epoch}轮，Test Loss={best_test_loss:.4f}")
                print("="*60)
                break
            
        # 早停条件3：训练loss过小
        if avg_train_loss < 0.01:
            print("\n" + "="*60)
            print("训练loss过小，可能过拟合！停止训练")
            print(f"最佳模型来自第{best_epoch}轮，Test Loss={best_test_loss:.4f}")
            print("="*60)
            break
    
    # 加载最佳模型
    model.load_state_dict(best_model_wts)
    
    # 绘制训练曲线
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(test_losses, label='Test Loss')
    plt.axvline(x=best_epoch-1, color='red', linestyle='--', alpha=0.5, label=f'Best Epoch {best_epoch}')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training History')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(test_losses, label='Test Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (log scale)')
    plt.yscale('log')
    plt.title('Training History (Log Scale)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(r'D:\yan1\results\training_history.png', dpi=150)
    plt.show()
    
    return model, train_losses, test_losses

def test(model, trainloader, testloader, device):
    model.to(device)
    model.eval()
    
    predict = []
    with torch.no_grad():
        for data in trainloader:
            x, y = data
            x = x.to(device)
            output = model(x)
            predict.extend(output.reshape(len(y)).to("cpu").numpy())
        for data in testloader:
            x, y = data
            x = x.to(device)
            output = model(x)
            predict.extend(output.reshape(len(y)).to("cpu").numpy())
    
    return model, predict

def get_skills(pc, predict):
    train_obs = pc[0:34]
    test_obs = pc[34:46]
    train_pre = predict[0:34]
    test_pre = predict[34:46]
    
    tcc_train, _ = sps.pearsonr(train_obs, train_pre)
    tcc_test, _ = sps.pearsonr(test_obs, test_pre)
    
    rmse_train = math.sqrt(np.sum((train_obs - train_pre)**2) / len(train_obs))
    rmse_test = math.sqrt(np.sum((test_obs - test_pre)**2) / len(test_obs))
    
    mse_train = np.sum((train_obs - train_pre)**2) / len(train_obs)
    mse_train_cli = np.sum((train_obs - np.mean(train_obs))**2) / len(train_obs)
    msss_train = 1 - mse_train / mse_train_cli
    
    mse_test = np.sum((test_obs - test_pre)**2) / len(test_obs)
    mse_test_cli = np.sum((test_obs - np.mean(test_obs))**2) / len(test_obs)
    msss_test = 1 - mse_test / mse_test_cli
    
    train_obs_anom = train_obs - np.mean(train_obs)
    train_pre_anom = train_pre - np.mean(train_pre)
    test_obs_anom = test_obs - np.mean(test_obs)
    test_pre_anom = test_pre - np.mean(test_pre)
    
    ssr_train = sum(i > 0 for i in train_obs_anom * train_pre_anom) / len(train_obs)
    ssr_test = sum(i > 0 for i in test_obs_anom * test_pre_anom) / len(test_obs)
    
    train = (tcc_train, rmse_train, msss_train, ssr_train)
    test = (tcc_test, rmse_test, msss_test, ssr_test)
    
    return train, test

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

# ============ 主程序 ============
setup_seed(114514)

# 加载数据
traincmip = MyDataset(type='train_cmip')
trainobs = MyDataset(type='train_obs')
testobs = MyDataset(type='test')

# 检查数据
x, y = trainobs[0]
print(f'\n数据维度检查:')
print(f'输入X形状: {x.shape}')
print(f'输出Y形状: {y.shape}')
print(f'输出Y值: {y.item():.4f}')

# DataLoader
batch_size = 200
trainloader = DataLoader(traincmip, batch_size=batch_size, shuffle=False, drop_last=False)
trainloader_obs = DataLoader(trainobs, batch_size=batch_size, shuffle=False, drop_last=False)
testloader = DataLoader(testobs, batch_size=batch_size, shuffle=False, drop_last=False)

# 模型设置
model = CNN()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f'使用设备: {device}\n')

# 优化器设置（使用改进的参数）
optim = torch.optim.Adam(model.parameters(), lr=0.00049, weight_decay=0.0001)  # 调整学习率和添加权重衰减

# 学习率调度器（当验证loss不降低时减小学习率）
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optim, 
    mode='min',         # 监控最小化指标
    factor=0.5,         # 学习率衰减因子
    patience=10,        # 等待10轮
    verbose=True,       # 打印学习率变化
    min_lr=1e-6        # 最小学习率
)

loss_fn = nn.MSELoss()

# 训练模型（最多60轮，但会早停）
max_epochs = 60  # 减少最大轮数
patience = 15    # 早停耐心值

model_trained, train_losses, test_losses = train_with_early_stopping(
    model, trainloader, testloader, optim, scheduler, 
    max_epochs, loss_fn, device, patience
)

# 测试
print("\n开始测试...")
model1, predict1 = test(model_trained, trainloader_obs, testloader, device)

# 获取标准化的观测值
# 获取标准化后的IITM观测降水
june_std = trainobs.ydata.copy()

# 评估预测技巧
train1, test1 = get_skills(june_std, predict1)

print("\n" + "=" * 70)
print(" 评估结果（标准化序列）")
print("=" * 70)
print(f'训练集 (1979-2012):')
print(f'  TCC={train1[0]:.3f}, RMSE={train1[1]:.3f}, MSSS={train1[2]:.3f}, SSR={train1[3]:.3f}')
print(f'测试集 (2013-2024):')
print(f'  TCC={test1[0]:.3f}, RMSE={test1[1]:.3f}, MSSS={test1[2]:.3f}, SSR={test1[3]:.3f}')

# 统计预测结果
print(f'\n预测值统计（标准化）:')
print(f'  范围: [{np.min(predict1):.3f}, {np.max(predict1):.3f}]')
print(f'  均值: {np.mean(predict1):.3f}')
print(f'  标准差: {np.std(predict1):.3f}')

# 保存结果
os.makedirs(r'D:\yan1\results_June', exist_ok=True)

years = np.arange(1979, 2025)
results_df = pd.DataFrame({
    'Year': years,
    'Observed_std': june_std,
    'Predicted_std': predict1,
    'Error': june_std - predict1
})

csv_path = r'D:\yan1\results\June_AIRI_AIprediction.csv'
results_df.to_csv(csv_path, index=False)
print(f'\n结果已保存至: {csv_path}')

