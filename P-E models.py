import cmaps
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import xarray as xr
import numpy as np
import pandas as pd
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import linregress
from scipy.ndimage import gaussian_filter
import cartopy.util as cutil
from cartopy.io.shapereader import Reader
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from modplot import *
from scipy.ndimage import gaussian_filter1d
import regionmask
import geopandas as gpd
from scipy.stats import pearsonr
plt.rcParams["font.family"] = "Times New Roman"

def bzh(data):
    mu = np.mean(data, axis=0)
    sigma = np.std(data, axis=0)
    return (data - mu) / sigma

def compute_temporal_correlation(obs, model):
    n_time = obs.shape[0]
    obs_mean = np.mean(obs, axis=0)
    model_mean = np.mean(model, axis=0)
    covariance = np.sum((obs - obs_mean) * (model - model_mean), axis=0) / (n_time - 1)
    std_obs = np.std(obs, axis=0, ddof=1)
    std_model = np.std(model, axis=0, ddof=1)
    return covariance / (std_obs * std_model)

def calculate_msss(observed, predicted):
    mse_model = np.mean((predicted - observed) ** 2)
    mse_climatology = np.mean((np.mean(observed) - observed) ** 2)
    return 1 - (mse_model / mse_climatology)

##————————————————————————————————————————————————————————————————————————————
#6月————————————————————————————————————————————————————————————————————
file_path = r"C:\Users\lenovo\Desktop\0519\IITM数据.xlsx"
df = pd.read_excel(file_path, sheet_name="all")
june = df[(df["year"] >= 1979) & (df["year"] <= 2012)]["june"]
ja = df[(df["year"] >= 1979) & (df["year"] <= 2012)]["ja"]
so = df[(df["year"] >= 1979) & (df["year"] <= 2012)]["so"]

june_obs_qian = bzh(june)
ja_obs_qian = bzh(ja)
so_obs_qian = bzh(so)
jjaso_obs_qian = bzh(june+ja+so)

data = xr.open_dataset(r"D:\yan1\data\sst.mnmean.nc") 
lon = data['lon']
lat = data['lat']
sst2 = data['sst'].loc[data.time.dt.month.isin([2])].loc['1979':'2012'].values
sst3 = data['sst'].loc[data.time.dt.month.isin([3])].loc['1979':'2012'].values
sst4 = data['sst'].loc[data.time.dt.month.isin([4])].loc['1979':'2012'].values
sst5 = data['sst'].loc[data.time.dt.month.isin([5])].loc['1979':'2012'].values
sst6 = data['sst'].loc[data.time.dt.month.isin([6])].loc['1979':'2012'].values
sst1 = data['sst'].loc[data.time.dt.month.isin([1])].loc['1979':'2012'].values
sst12 = data['sst'].loc[data.time.dt.month.isin([12])].loc['1978':'2011'].values

sst45121 = (sst4+sst5)/2-(sst1+sst12)/2
sst45121_nonan = np.nan_to_num(sst45121, nan=-999)
r_sst45121 = np.zeros((len(lat),len(lon)))
p_sst45121 = np.zeros((len(lat),len(lon)))
for i in range(len(lat)):
    for j in range(len(lon)):
        r_sst45121[i,j],p_sst45121[i,j] = pearsonr(june,sst45121_nonan[:,i,j])
r_sst45121_90 = np.where(np.abs(p_sst45121) < 0.1, r_sst45121, np.nan)
r_sst45121_90 = xr.DataArray(data=r_sst45121_90,coords={ 'lat': np.arange(89,-89,-2), 'lon': np.arange(0,360,2)},dims=[ 'lat','lon'])
sst_45121 = sst_45121=xr.DataArray(data=sst45121,coords={ 'year': np.arange(1979,2012+1,1),'lat': np.arange(89,-89,-2), 'lon': np.arange(0,360,2)},dims=[ 'year','lat', 'lon'])
SST_45121 = sst_45121 * r_sst45121_90.broadcast_like(sst_45121)
coslat1 = np.cos(np.deg2rad(SST_45121.coords['lat'].values))
wgts1 = np.sqrt(coslat1)[..., np.newaxis]
SST_45121_weighted = SST_45121*wgts1
NPT0 = SST_45121_weighted.sel(lat=slice(40,10),lon=slice(145,240))
NPT0 = np.nanmean(NPT0,axis=(1,2))
NPT0 = bzh(NPT0)

sst34121 = (sst3+sst4)/2-(sst1+sst12)/2
sst34121_nonan = np.nan_to_num(sst34121, nan=-999)
r_sst34121 = np.zeros((len(lat),len(lon)))
p_sst34121 = np.zeros((len(lat),len(lon)))
for i in range(len(lat)):
    for j in range(len(lon)):
        r_sst34121[i,j],p_sst34121[i,j] = pearsonr(june,sst34121_nonan[:,i,j])
r_sst34121_90 = np.where(np.abs(p_sst34121) < 0.1, r_sst34121, np.nan)
r_sst34121_90 = xr.DataArray(data=r_sst34121_90,coords={ 'lat': np.arange(89,-89,-2), 'lon': np.arange(0,360,2)},dims=[ 'lat','lon'])
sst_34121 = sst_34121=xr.DataArray(data=sst34121,coords={ 'year': np.arange(1979,2012+1,1),'lat': np.arange(89,-89,-2), 'lon': np.arange(0,360,2)},dims=[ 'year','lat', 'lon'])
SST_34121 = sst_34121 * r_sst34121_90.broadcast_like(sst_34121)
coslat1 = np.cos(np.deg2rad(SST_34121.coords['lat'].values))
wgts1 = np.sqrt(coslat1)[..., np.newaxis]
SST_34121_weighted = SST_34121*wgts1
NPT1 = SST_34121_weighted.sel(lat=slice(40,10),lon=slice(145,240))
NPT1 = np.nanmean(NPT1,axis=(1,2))
NPT1 = bzh(NPT1)

sst23121 = (sst2+sst3)/2-(sst1+sst12)/2
sst23121_nonan = np.nan_to_num(sst23121, nan=-999)
r_sst23121 = np.zeros((len(lat),len(lon)))
p_sst23121 = np.zeros((len(lat),len(lon)))
for i in range(len(lat)):
    for j in range(len(lon)):
        r_sst23121[i,j],p_sst23121[i,j] = pearsonr(june,sst23121_nonan[:,i,j])
r_sst23121_90 = np.where(np.abs(p_sst23121) < 0.1, r_sst23121, np.nan)
r_sst23121_90 = xr.DataArray(data=r_sst23121_90,coords={ 'lat': np.arange(89,-89,-2), 'lon': np.arange(0,360,2)},dims=[ 'lat','lon'])
sst_23121 = sst_23121=xr.DataArray(data=sst23121,coords={ 'year': np.arange(1979,2012+1,1),'lat': np.arange(89,-89,-2), 'lon': np.arange(0,360,2)},dims=[ 'year','lat', 'lon'])
SST_23121 = sst_23121 * r_sst23121_90.broadcast_like(sst_23121)
coslat1 = np.cos(np.deg2rad(SST_23121.coords['lat'].values))
wgts1 = np.sqrt(coslat1)[..., np.newaxis]
SST_23121_weighted = SST_23121*wgts1
NPT2 = SST_23121_weighted.sel(lat=slice(40,10),lon=slice(145,240))
NPT2 = np.nanmean(NPT2,axis=(1,2))
NPT2 = bzh(NPT2)

sst12121 = (sst1+sst2)/2-(sst1+sst12)/2
sst12121_nonan = np.nan_to_num(sst12121, nan=-999)
r_sst12121 = np.zeros((len(lat),len(lon)))
p_sst12121 = np.zeros((len(lat),len(lon)))
for i in range(len(lat)):
    for j in range(len(lon)):
        r_sst12121[i,j],p_sst12121[i,j] = pearsonr(june,sst12121_nonan[:,i,j])
r_sst12121_90 = np.where(np.abs(p_sst12121) < 0.1, r_sst12121, np.nan)
r_sst12121_90 = xr.DataArray(data=r_sst12121_90,coords={ 'lat': np.arange(89,-89,-2), 'lon': np.arange(0,360,2)},dims=[ 'lat','lon'])
sst_12121 = sst_12121=xr.DataArray(data=sst12121,coords={ 'year': np.arange(1979,2012+1,1),'lat': np.arange(89,-89,-2), 'lon': np.arange(0,360,2)},dims=[ 'year','lat', 'lon'])
SST_12121 = sst_12121 * r_sst12121_90.broadcast_like(sst_12121)
coslat1 = np.cos(np.deg2rad(SST_12121.coords['lat'].values))
wgts1 = np.sqrt(coslat1)[..., np.newaxis]
SST_12121_weighted = SST_12121*wgts1
NPT3 = SST_12121_weighted.sel(lat=slice(40,10),lon=slice(145,240))
NPT3 = np.nanmean(NPT3,axis=(1,2))
NPT3 = bzh(NPT3)

pre_june_lead0_qian=0.563*NPT0
pre_june_lead1_qian=0.519*NPT1
pre_june_lead2_qian=0.492*NPT2
pre_june_lead3_qian=0.458*NPT3

#78月——————————————————————————————————————————————————————————————————————
sst56121 = (sst5+sst6)/2-(sst12+sst1)/2
sst56121_nonan = np.nan_to_num(sst56121, nan=-999)
r_sst56121 = np.zeros((len(lat),len(lon)))
p_sst56121 = np.zeros((len(lat),len(lon)))
for i in range(len(lat)):
    for j in range(len(lon)):
        r_sst56121[i,j],p_sst56121[i,j] = pearsonr(ja,sst56121_nonan[:,i,j])
r_sst56121_90 = np.where(np.abs(p_sst56121) < 0.1, r_sst56121, np.nan)
r_sst56121_90 = xr.DataArray(data=r_sst56121_90,coords={ 'lat': np.arange(89,-89,-2), 'lon': np.arange(0,360,2)},dims=[ 'lat','lon'])
sst_56121 = xr.DataArray(data=sst56121,coords={ 'year': np.arange(1979,2012+1,1),'lat': np.arange(89,-89,-2), 'lon': np.arange(0,360,2)},dims=[ 'year','lat', 'lon'])
SST_56121 = sst_56121 * r_sst56121_90.broadcast_like(sst_56121)
coslat1 = np.cos(np.deg2rad(SST_56121.coords['lat'].values))
wgts1 = np.sqrt(coslat1)[..., np.newaxis]
SST_56121_weighted = SST_56121*wgts1
EPT0 = SST_56121_weighted.sel(lat=slice(20,-15),lon=slice(160,280))
EPT0 = np.nanmean(EPT0,axis=(1,2))
EPT0 = bzh(EPT0)

sst45121 = (sst4+sst5)/2-(sst1+sst12)/2
sst45121_nonan = np.nan_to_num(sst45121, nan=-999)
r_sst45121 = np.zeros((len(lat),len(lon)))
p_sst45121 = np.zeros((len(lat),len(lon)))
for i in range(len(lat)):
    for j in range(len(lon)):
        r_sst45121[i,j],p_sst45121[i,j] = pearsonr(ja,sst45121_nonan[:,i,j])
r_sst45121_90 = np.where(np.abs(p_sst45121) < 0.1, r_sst45121, np.nan)
r_sst45121_90 = xr.DataArray(data=r_sst45121_90,coords={ 'lat': np.arange(89,-89,-2), 'lon': np.arange(0,360,2)},dims=[ 'lat','lon'])
sst_45121 = sst_45121=xr.DataArray(data=sst45121,coords={ 'year': np.arange(1979,2012+1,1),'lat': np.arange(89,-89,-2), 'lon': np.arange(0,360,2)},dims=[ 'year','lat', 'lon'])
SST_45121 = sst_45121 * r_sst45121_90.broadcast_like(sst_45121)
coslat1 = np.cos(np.deg2rad(SST_45121.coords['lat'].values))
wgts1 = np.sqrt(coslat1)[..., np.newaxis]
SST_45121_weighted = SST_45121*wgts1
EPT1 = SST_45121_weighted.sel(lat=slice(20,-15),lon=slice(160,280))
EPT1 = np.nanmean(EPT1,axis=(1,2))
EPT1 = bzh(EPT1)

sst34121 = (sst3+sst4)/2-(sst1+sst12)/2
sst34121_nonan = np.nan_to_num(sst34121, nan=-999)
r_sst34121 = np.zeros((len(lat),len(lon)))
p_sst34121 = np.zeros((len(lat),len(lon)))
for i in range(len(lat)):
    for j in range(len(lon)):
        r_sst34121[i,j],p_sst34121[i,j] = pearsonr(ja,sst34121_nonan[:,i,j])
r_sst34121_90 = np.where(np.abs(p_sst34121) < 0.1, r_sst34121, np.nan)
r_sst34121_90 = xr.DataArray(data=r_sst34121_90,coords={ 'lat': np.arange(89,-89,-2), 'lon': np.arange(0,360,2)},dims=[ 'lat','lon'])
sst_34121 = sst_34121=xr.DataArray(data=sst34121,coords={ 'year': np.arange(1979,2012+1,1),'lat': np.arange(89,-89,-2), 'lon': np.arange(0,360,2)},dims=[ 'year','lat', 'lon'])
SST_34121 = sst_34121 * r_sst34121_90.broadcast_like(sst_34121)
coslat1 = np.cos(np.deg2rad(SST_34121.coords['lat'].values))
wgts1 = np.sqrt(coslat1)[..., np.newaxis]
SST_34121_weighted = SST_34121*wgts1
EPT2 = SST_34121_weighted.sel(lat=slice(20,-15),lon=slice(160,280))
EPT2 = np.nanmean(EPT2,axis=(1,2))
EPT2 = bzh(EPT2)

sst23121 = (sst2+sst3)/2-(sst1+sst12)/2
sst23121_nonan = np.nan_to_num(sst23121, nan=-999)
r_sst23121 = np.zeros((len(lat),len(lon)))
p_sst23121 = np.zeros((len(lat),len(lon)))
for i in range(len(lat)):
    for j in range(len(lon)):
        r_sst23121[i,j],p_sst23121[i,j] = pearsonr(ja,sst23121_nonan[:,i,j])
r_sst23121_90 = np.where(np.abs(p_sst23121) < 0.1, r_sst23121, np.nan)
r_sst23121_90 = xr.DataArray(data=r_sst23121_90,coords={ 'lat': np.arange(89,-89,-2), 'lon': np.arange(0,360,2)},dims=[ 'lat','lon'])
sst_23121 = sst_23121=xr.DataArray(data=sst23121,coords={ 'year': np.arange(1979,2012+1,1),'lat': np.arange(89,-89,-2), 'lon': np.arange(0,360,2)},dims=[ 'year','lat', 'lon'])
SST_23121 = sst_23121 * r_sst23121_90.broadcast_like(sst_23121)
coslat1 = np.cos(np.deg2rad(SST_23121.coords['lat'].values))
wgts1 = np.sqrt(coslat1)[..., np.newaxis]
SST_23121_weighted = SST_23121*wgts1
EPT3 = SST_23121_weighted.sel(lat=slice(20,-15),lon=slice(160,280))
EPT3 = np.nanmean(EPT3,axis=(1,2))
EPT3 = bzh(EPT3)

pre_ja_lead0_qian=0.386*EPT0
pre_ja_lead1_qian=0.386*EPT1
pre_ja_lead2_qian=0.436*EPT2
pre_ja_lead3_qian=0.406*EPT3

#910月——————————————————————————————————————————————————————————————————————————————————————
data = xr.open_dataset(r"D:\yan1\data\slp.nc") 
lon = data['lon']
lat = data['lat']

slp3 = data['prmsl'].loc[data.time.dt.month.isin([3])].loc['1979':'2012'].values
slp4 = data['prmsl'].loc[data.time.dt.month.isin([4])].loc['1979':'2012'].values
slp5 = data['prmsl'].loc[data.time.dt.month.isin([5])].loc['1979':'2012'].values
slp6 = data['prmsl'].loc[data.time.dt.month.isin([6])].loc['1979':'2012'].values
slp7 = data['prmsl'].loc[data.time.dt.month.isin([7])].loc['1979':'2012'].values
slp8 = data['prmsl'].loc[data.time.dt.month.isin([8])].loc['1979':'2012'].values

slp86 = slp8-slp6
r_slp86 = np.zeros((len(lat),len(lon)))
p_slp86 = np.zeros((len(lat),len(lon)))
for i in range(len(lat)):
    for j in range(len(lon)):
        r_slp86[i,j],p_slp86[i,j] = pearsonr(so,slp86[:,i,j])
r_slp86_90 = np.where(np.abs(p_slp86) < 0.1, r_slp86, np.nan)
r_slp86_90 = xr.DataArray(data=r_slp86_90,coords={ 'lat': np.arange(-90,91,1), 'lon': np.arange(0,360,1)},dims=[ 'lat','lon'])
slp86 = xr.DataArray(data=slp86,coords={ 'year': np.arange(1979,2012+1,1),'lat': np.arange(-90,91,1), 'lon': np.arange(0,360,1)},dims=[ 'year','lat', 'lon'])
SLP86 = slp86 * r_slp86_90.broadcast_like(slp86)
coslat1 = np.cos(np.deg2rad(SLP86.coords['lat'].values))
wgts1 = np.sqrt(coslat1)[..., np.newaxis]
SLP86_weighted = SLP86*wgts1
EPH0 = SLP86_weighted.sel(lat=slice(-25,10),lon=slice(180,280))
EPH0 = np.nanmean(EPH0,axis=(1,2))
EPH0 = bzh(EPH0)

slp75 = slp7-slp5
r_slp75 = np.zeros((len(lat),len(lon)))
p_slp75 = np.zeros((len(lat),len(lon)))
for i in range(len(lat)):
    for j in range(len(lon)):
        r_slp75[i,j],p_slp75[i,j] = pearsonr(so,slp75[:,i,j])
r_slp75_90 = np.where(np.abs(p_slp75) < 0.1, r_slp75, np.nan)
r_slp75_90 = xr.DataArray(data=r_slp75_90,coords={ 'lat': np.arange(-90,91,1), 'lon': np.arange(0,360,1)},dims=[ 'lat','lon'])
slp75 = xr.DataArray(data=slp75,coords={ 'year': np.arange(1979,2012+1,1),'lat': np.arange(-90,91,1), 'lon': np.arange(0,360,1)},dims=[ 'year','lat', 'lon'])
SLP75 = slp75 * r_slp75_90.broadcast_like(slp75)
coslat1 = np.cos(np.deg2rad(SLP75.coords['lat'].values))
wgts1 = np.sqrt(coslat1)[..., np.newaxis]
SLP75_weighted = SLP75*wgts1
EPH1 = SLP75_weighted.sel(lat=slice(-25,10),lon=slice(180,280))
EPH1 = np.nanmean(EPH1,axis=(1,2))
EPH1 = bzh(EPH1)

slp64 = slp6-slp4
r_slp64 = np.zeros((len(lat),len(lon)))
p_slp64 = np.zeros((len(lat),len(lon)))
for i in range(len(lat)):
    for j in range(len(lon)):
        r_slp64[i,j],p_slp64[i,j] = pearsonr(so,slp64[:,i,j])
r_slp64_90 = np.where(np.abs(p_slp64) < 0.1, r_slp64, np.nan)
r_slp64_90 = xr.DataArray(data=r_slp64_90,coords={ 'lat': np.arange(-90,91,1), 'lon': np.arange(0,360,1)},dims=[ 'lat','lon'])
slp64 = xr.DataArray(data=slp64,coords={ 'year': np.arange(1979,2012+1,1),'lat': np.arange(-90,91,1), 'lon': np.arange(0,360,1)},dims=[ 'year','lat', 'lon'])
SLP64 = slp64 * r_slp64_90.broadcast_like(slp64)
coslat1 = np.cos(np.deg2rad(SLP64.coords['lat'].values))
wgts1 = np.sqrt(coslat1)[..., np.newaxis]
SLP64_weighted = SLP64*wgts1
EPH2 = SLP64_weighted.sel(lat=slice(-25,10),lon=slice(180,280))
EPH2 = np.nanmean(EPH2,axis=(1,2))
EPH2 = bzh(EPH2)

slp53 = slp5-slp3
r_slp53 = np.zeros((len(lat),len(lon)))
p_slp53 = np.zeros((len(lat),len(lon)))
for i in range(len(lat)):
    for j in range(len(lon)):
        r_slp53[i,j],p_slp53[i,j] = pearsonr(so,slp53[:,i,j])
r_slp53_90 = np.where(np.abs(p_slp53) < 0.1, r_slp53, np.nan)
r_slp53_90 = xr.DataArray(data=r_slp53_90,coords={ 'lat': np.arange(-90,91,1), 'lon': np.arange(0,360,1)},dims=[ 'lat','lon'])
slp53 = xr.DataArray(data=slp53,coords={ 'year': np.arange(1979,2012+1,1),'lat': np.arange(-90,91,1), 'lon': np.arange(0,360,1)},dims=[ 'year','lat', 'lon'])
SLP53 = slp53 * r_slp53_90.broadcast_like(slp53)
coslat1 = np.cos(np.deg2rad(SLP53.coords['lat'].values))
wgts1 = np.sqrt(coslat1)[..., np.newaxis]
SLP53_weighted = SLP53*wgts1
EPH3 = SLP53_weighted.sel(lat=slice(-25,10),lon=slice(180,280))
EPH3 = np.nanmean(EPH3,axis=(1,2))
EPH3 = bzh(EPH3)

slp78 = (slp7+slp8)/2
slp78_nonan = np.nan_to_num(slp78, nan=-999)
r_slp78 = np.zeros((len(lat),len(lon)))
p_slp78 = np.zeros((len(lat),len(lon)))
for i in range(len(lat)):
    for j in range(len(lon)):
        r_slp78[i,j],p_slp78[i,j] = pearsonr(so,slp78_nonan[:,i,j])
r_slp78_90 = np.where(np.abs(p_slp78) < 0.1, r_slp78, np.nan)
r_slp78_90 = xr.DataArray(data=r_slp78_90,coords={ 'lat': np.arange(-90,91,1), 'lon': np.arange(0,360,1)},dims=[ 'lat','lon'])
slp_78 = xr.DataArray(data=slp78,coords={ 'year': np.arange(1979,2012+1,1),'lat': np.arange(-90,91,1), 'lon': np.arange(0,360,1)},dims=[ 'year','lat', 'lon'])
SLP_78 = slp_78 * r_slp78_90.broadcast_like(slp_78)
coslat1 = np.cos(np.deg2rad(SLP_78.coords['lat'].values))
wgts1 = np.sqrt(coslat1)[..., np.newaxis]
SLP_78_weighted = SLP_78*wgts1
WCPH0 = SLP_78_weighted.sel(lat=slice(-40,40),lon=slice(80,230))
WCPH0 = np.nanmean(WCPH0,axis=(1,2))
WCPH0 = bzh(WCPH0)

slp67 = (slp6+slp7)/2
slp67_nonan = np.nan_to_num(slp67, nan=-999)
r_slp67 = np.zeros((len(lat),len(lon)))
p_slp67 = np.zeros((len(lat),len(lon)))
for i in range(len(lat)):
    for j in range(len(lon)):
        r_slp67[i,j],p_slp67[i,j] = pearsonr(so,slp67_nonan[:,i,j])
r_slp67_90 = np.where(np.abs(p_slp67) < 0.1, r_slp67, np.nan)
r_slp67_90 = xr.DataArray(data=r_slp67_90,coords={ 'lat': np.arange(-90,91,1), 'lon': np.arange(0,360,1)},dims=[ 'lat','lon'])
slp_67 = xr.DataArray(data=slp67,coords={ 'year': np.arange(1979,2012+1,1),'lat': np.arange(-90,91,1), 'lon': np.arange(0,360,1)},dims=[ 'year','lat', 'lon'])
SLP_67 = slp_67 * r_slp67_90.broadcast_like(slp_67)
coslat1 = np.cos(np.deg2rad(SLP_67.coords['lat'].values))
wgts1 = np.sqrt(coslat1)[..., np.newaxis]
SLP_67_weighted = SLP_67*wgts1
WCPH1 = SLP_67_weighted.sel(lat=slice(-40,40),lon=slice(80,230))
WCPH1 = np.nanmean(WCPH1,axis=(1,2))
WCPH1 = bzh(WCPH1)

slp56 = (slp5+slp6)/2
slp56_nonan = np.nan_to_num(slp56, nan=-999)
r_slp56 = np.zeros((len(lat),len(lon)))
p_slp56 = np.zeros((len(lat),len(lon)))
for i in range(len(lat)):
    for j in range(len(lon)):
        r_slp56[i,j],p_slp56[i,j] = pearsonr(so,slp56_nonan[:,i,j])
r_slp56_90 = np.where(np.abs(p_slp56) < 0.1, r_slp56, np.nan)
r_slp56_90 = xr.DataArray(data=r_slp56_90,coords={ 'lat': np.arange(-90,91,1), 'lon': np.arange(0,360,1)},dims=[ 'lat','lon'])
slp_56 = xr.DataArray(data=slp56,coords={ 'year': np.arange(1979,2012+1,1),'lat': np.arange(-90,91,1), 'lon': np.arange(0,360,1)},dims=[ 'year','lat', 'lon'])
SLP_56 = slp_56 * r_slp56_90.broadcast_like(slp_56)
coslat1 = np.cos(np.deg2rad(SLP_56.coords['lat'].values))
wgts1 = np.sqrt(coslat1)[..., np.newaxis]
SLP_56_weighted = SLP_56*wgts1
WCPH2 = SLP_56_weighted.sel(lat=slice(-40,40),lon=slice(80,230))
WCPH2 = np.nanmean(WCPH2,axis=(1,2))
WCPH2 = bzh(WCPH2)

slp45 = (slp4+slp5)/2
slp45_nonan = np.nan_to_num(slp45, nan=-999)
r_slp45 = np.zeros((len(lat),len(lon)))
p_slp45 = np.zeros((len(lat),len(lon)))
for i in range(len(lat)):
    for j in range(len(lon)):
        r_slp45[i,j],p_slp45[i,j] = pearsonr(so,slp45_nonan[:,i,j])
r_slp45_90 = np.where(np.abs(p_slp45) < 0.1, r_slp45, np.nan)
r_slp45_90 = xr.DataArray(data=r_slp45_90,coords={ 'lat': np.arange(-90,91,1), 'lon': np.arange(0,360,1)},dims=[ 'lat','lon'])
slp_45 = xr.DataArray(data=slp45,coords={ 'year': np.arange(1979,2012+1,1),'lat': np.arange(-90,91,1), 'lon': np.arange(0,360,1)},dims=[ 'year','lat', 'lon'])
SLP_45 = slp_45 * r_slp45_90.broadcast_like(slp_45)
coslat1 = np.cos(np.deg2rad(SLP_45.coords['lat'].values))
wgts1 = np.sqrt(coslat1)[..., np.newaxis]
SLP_45_weighted = SLP_45*wgts1
WCPH3 = SLP_45_weighted.sel(lat=slice(-40,40),lon=slice(80,230))
WCPH3 = np.nanmean(WCPH3,axis=(1,2))
WCPH3 = bzh(WCPH3)

pre_so_lead0_qian=0.574*WCPH0+0.33*EPH0
pre_so_lead1_qian=0.523*WCPH1+0.09*EPH1
pre_so_lead2_qian=0.586*WCPH2+0.045*EPH2
pre_so_lead3_qian=0.504*WCPH3+0.183*EPH3

pre_jjaso_lead0_qian=pre_june_lead0_qian + pre_ja_lead0_qian + pre_so_lead0_qian
pre_jjaso_lead1_qian=pre_june_lead1_qian + pre_ja_lead1_qian + pre_so_lead1_qian
pre_jjaso_lead2_qian=pre_june_lead2_qian + pre_ja_lead2_qian + pre_so_lead2_qian
pre_jjaso_lead3_qian=pre_june_lead3_qian + pre_ja_lead3_qian + pre_so_lead3_qian

##独立预测期——————————————————————————————————————————————————————
#6月————————————————————————————————————————————————————————————————————
file_path = r"C:\Users\lenovo\Desktop\0519\IITM数据.xlsx"
df = pd.read_excel(file_path, sheet_name="all")
june = df[(df["year"] >= 2013) & (df["year"] <= 2024)]["june"]
ja = df[(df["year"] >= 2013) & (df["year"] <= 2024)]["ja"]
so = df[(df["year"] >= 2013) & (df["year"] <= 2024)]["so"]

june_obs_hou = bzh(june)
ja_obs_hou = bzh(ja)
so_obs_hou = bzh(so)
jjaso_obs_hou = bzh(june+ja+so)

data = xr.open_dataset(r"D:\yan1\data\sst.mnmean.nc") 
lon = data['lon']
lat = data['lat']
sst2 = data['sst'].loc[data.time.dt.month.isin([2])].loc['2013':'2024'].values
sst3 = data['sst'].loc[data.time.dt.month.isin([3])].loc['2013':'2024'].values
sst4 = data['sst'].loc[data.time.dt.month.isin([4])].loc['2013':'2024'].values
sst5 = data['sst'].loc[data.time.dt.month.isin([5])].loc['2013':'2024'].values
sst6 = data['sst'].loc[data.time.dt.month.isin([6])].loc['2013':'2024'].values
sst1 = data['sst'].loc[data.time.dt.month.isin([1])].loc['2013':'2024'].values
sst12 = data['sst'].loc[data.time.dt.month.isin([12])].loc['2012':'2023'].values

sst45121 = (sst4+sst5)/2-(sst1+sst12)/2
sst45121_nonan = np.nan_to_num(sst45121, nan=-999)
r_sst45121 = np.zeros((len(lat),len(lon)))
p_sst45121 = np.zeros((len(lat),len(lon)))
for i in range(len(lat)):
    for j in range(len(lon)):
        r_sst45121[i,j],p_sst45121[i,j] = pearsonr(june,sst45121_nonan[:,i,j])
r_sst45121_90 = np.where(np.abs(p_sst45121) < 0.1, r_sst45121, np.nan)
r_sst45121_90 = xr.DataArray(data=r_sst45121_90,coords={ 'lat': np.arange(89,-89,-2), 'lon': np.arange(0,360,2)},dims=[ 'lat','lon'])
sst_45121 = xr.DataArray(data=sst45121,coords={ 'year': np.arange(2013,2024+1,1),'lat': np.arange(89,-89,-2), 'lon': np.arange(0,360,2)},dims=[ 'year','lat', 'lon'])
SST_45121 = sst_45121 * r_sst45121_90.broadcast_like(sst_45121)
coslat1 = np.cos(np.deg2rad(SST_45121.coords['lat'].values))
wgts1 = np.sqrt(coslat1)[..., np.newaxis]
SST_45121_weighted = SST_45121*wgts1
NPT0_hou = SST_45121_weighted.sel(lat=slice(40,10),lon=slice(145,240))
NPT0_hou = np.nanmean(NPT0_hou,axis=(1,2))
NPT0_hou = bzh(NPT0_hou)

sst34121 = (sst3+sst4)/2-(sst1+sst12)/2
sst34121_nonan = np.nan_to_num(sst34121, nan=-999)
r_sst34121 = np.zeros((len(lat),len(lon)))
p_sst34121 = np.zeros((len(lat),len(lon)))
for i in range(len(lat)):
    for j in range(len(lon)):
        r_sst34121[i,j],p_sst34121[i,j] = pearsonr(june,sst34121_nonan[:,i,j])
r_sst34121_90 = np.where(np.abs(p_sst34121) < 0.1, r_sst34121, np.nan)
r_sst34121_90 = xr.DataArray(data=r_sst34121_90,coords={ 'lat': np.arange(89,-89,-2), 'lon': np.arange(0,360,2)},dims=[ 'lat','lon'])
sst_34121 = xr.DataArray(data=sst34121,coords={ 'year': np.arange(2013,2024+1,1),'lat': np.arange(89,-89,-2), 'lon': np.arange(0,360,2)},dims=[ 'year','lat', 'lon'])
SST_34121 = sst_34121 * r_sst34121_90.broadcast_like(sst_34121)
coslat1 = np.cos(np.deg2rad(SST_34121.coords['lat'].values))
wgts1 = np.sqrt(coslat1)[..., np.newaxis]
SST_34121_weighted = SST_34121*wgts1
NPT1_hou = SST_34121_weighted.sel(lat=slice(40,10),lon=slice(145,240))
NPT1_hou = np.nanmean(NPT1_hou,axis=(1,2))
NPT1_hou = bzh(NPT1_hou)

sst23121 = (sst2+sst3)/2-(sst1+sst12)/2
sst23121_nonan = np.nan_to_num(sst23121, nan=-999)
r_sst23121 = np.zeros((len(lat),len(lon)))
p_sst23121 = np.zeros((len(lat),len(lon)))
for i in range(len(lat)):
    for j in range(len(lon)):
        r_sst23121[i,j],p_sst23121[i,j] = pearsonr(june,sst23121_nonan[:,i,j])
r_sst23121_90 = np.where(np.abs(p_sst23121) < 0.1, r_sst23121, np.nan)
r_sst23121_90 = xr.DataArray(data=r_sst23121_90,coords={ 'lat': np.arange(89,-89,-2), 'lon': np.arange(0,360,2)},dims=[ 'lat','lon'])
sst_23121 = xr.DataArray(data=sst23121,coords={ 'year': np.arange(2013,2024+1,1),'lat': np.arange(89,-89,-2), 'lon': np.arange(0,360,2)},dims=[ 'year','lat', 'lon'])
SST_23121 = sst_23121 * r_sst23121_90.broadcast_like(sst_23121)
coslat1 = np.cos(np.deg2rad(SST_23121.coords['lat'].values))
wgts1 = np.sqrt(coslat1)[..., np.newaxis]
SST_23121_weighted = SST_23121*wgts1
NPT2_hou = SST_23121_weighted.sel(lat=slice(40,10),lon=slice(145,240))
NPT2_hou = np.nanmean(NPT2_hou,axis=(1,2))
NPT2_hou = bzh(NPT2_hou)

sst12121 = (sst1+sst2)/2-(sst1+sst12)/2
sst12121_nonan = np.nan_to_num(sst12121, nan=-999)
r_sst12121 = np.zeros((len(lat),len(lon)))
p_sst12121 = np.zeros((len(lat),len(lon)))
for i in range(len(lat)):
    for j in range(len(lon)):
        r_sst12121[i,j],p_sst12121[i,j] = pearsonr(june,sst12121_nonan[:,i,j])
r_sst12121_90 = np.where(np.abs(p_sst12121) < 0.1, r_sst12121, np.nan)
r_sst12121_90 = xr.DataArray(data=r_sst12121_90,coords={ 'lat': np.arange(89,-89,-2), 'lon': np.arange(0,360,2)},dims=[ 'lat','lon'])
sst_12121 = xr.DataArray(data=sst12121,coords={ 'year': np.arange(2013,2024+1,1),'lat': np.arange(89,-89,-2), 'lon': np.arange(0,360,2)},dims=[ 'year','lat', 'lon'])
SST_12121 = sst_12121 * r_sst12121_90.broadcast_like(sst_12121)
coslat1 = np.cos(np.deg2rad(SST_12121.coords['lat'].values))
wgts1 = np.sqrt(coslat1)[..., np.newaxis]
SST_12121_weighted = SST_12121*wgts1
NPT3_hou = SST_12121_weighted.sel(lat=slice(40,10),lon=slice(145,240))
NPT3_hou = np.nanmean(NPT3_hou,axis=(1,2))
NPT3_hou = bzh(NPT3_hou)

pre_june_lead0_hou=0.563*NPT0_hou
pre_june_lead1_hou=0.519*NPT1_hou
pre_june_lead2_hou=0.492*NPT2_hou
pre_june_lead3_hou=0.458*NPT3_hou

#78月——————————————————————————————————————————————————————————————————————
sst56121 = (sst5+sst6)/2-(sst12+sst1)/2
sst56121_nonan = np.nan_to_num(sst56121, nan=-999)
r_sst56121 = np.zeros((len(lat),len(lon)))
p_sst56121 = np.zeros((len(lat),len(lon)))
for i in range(len(lat)):
    for j in range(len(lon)):
        r_sst56121[i,j],p_sst56121[i,j] = pearsonr(ja,sst56121_nonan[:,i,j])
r_sst56121_90 = np.where(np.abs(p_sst56121) < 0.1, r_sst56121, np.nan)
r_sst56121_90 = xr.DataArray(data=r_sst56121_90,coords={ 'lat': np.arange(89,-89,-2), 'lon': np.arange(0,360,2)},dims=[ 'lat','lon'])
sst_56121 = xr.DataArray(data=sst56121,coords={ 'year': np.arange(2013,2024+1,1),'lat': np.arange(89,-89,-2), 'lon': np.arange(0,360,2)},dims=[ 'year','lat', 'lon'])
SST_56121 = sst_56121 * r_sst56121_90.broadcast_like(sst_56121)
coslat1 = np.cos(np.deg2rad(SST_56121.coords['lat'].values))
wgts1 = np.sqrt(coslat1)[..., np.newaxis]
SST_56121_weighted = SST_56121*wgts1
EPT0_hou = SST_56121_weighted.sel(lat=slice(20,-15),lon=slice(160,280))
EPT0_hou = np.nanmean(EPT0_hou,axis=(1,2))
EPT0_hou = bzh(EPT0_hou)

sst45121 = (sst4+sst5)/2-(sst1+sst12)/2
sst45121_nonan = np.nan_to_num(sst45121, nan=-999)
r_sst45121 = np.zeros((len(lat),len(lon)))
p_sst45121 = np.zeros((len(lat),len(lon)))
for i in range(len(lat)):
    for j in range(len(lon)):
        r_sst45121[i,j],p_sst45121[i,j] = pearsonr(ja,sst45121_nonan[:,i,j])
r_sst45121_90 = np.where(np.abs(p_sst45121) < 0.1, r_sst45121, np.nan)
r_sst45121_90 = xr.DataArray(data=r_sst45121_90,coords={ 'lat': np.arange(89,-89,-2), 'lon': np.arange(0,360,2)},dims=[ 'lat','lon'])
sst_45121 = xr.DataArray(data=sst45121,coords={ 'year': np.arange(2013,2024+1,1),'lat': np.arange(89,-89,-2), 'lon': np.arange(0,360,2)},dims=[ 'year','lat', 'lon'])
SST_45121 = sst_45121 * r_sst45121_90.broadcast_like(sst_45121)
coslat1 = np.cos(np.deg2rad(SST_45121.coords['lat'].values))
wgts1 = np.sqrt(coslat1)[..., np.newaxis]
SST_45121_weighted = SST_45121*wgts1
EPT1_hou = SST_45121_weighted.sel(lat=slice(20,-15),lon=slice(160,280))
EPT1_hou = np.nanmean(EPT1_hou,axis=(1,2))
EPT1_hou = bzh(EPT1_hou)

sst34121 = (sst3+sst4)/2-(sst1+sst12)/2
sst34121_nonan = np.nan_to_num(sst34121, nan=-999)
r_sst34121 = np.zeros((len(lat),len(lon)))
p_sst34121 = np.zeros((len(lat),len(lon)))
for i in range(len(lat)):
    for j in range(len(lon)):
        r_sst34121[i,j],p_sst34121[i,j] = pearsonr(ja,sst34121_nonan[:,i,j])
r_sst34121_90 = np.where(np.abs(p_sst34121) < 0.1, r_sst34121, np.nan)
r_sst34121_90 = xr.DataArray(data=r_sst34121_90,coords={ 'lat': np.arange(89,-89,-2), 'lon': np.arange(0,360,2)},dims=[ 'lat','lon'])
sst_34121 = xr.DataArray(data=sst34121,coords={ 'year': np.arange(2013,2024+1,1),'lat': np.arange(89,-89,-2), 'lon': np.arange(0,360,2)},dims=[ 'year','lat', 'lon'])
SST_34121 = sst_34121 * r_sst34121_90.broadcast_like(sst_34121)
coslat1 = np.cos(np.deg2rad(SST_34121.coords['lat'].values))
wgts1 = np.sqrt(coslat1)[..., np.newaxis]
SST_34121_weighted = SST_34121*wgts1
EPT2_hou = SST_34121_weighted.sel(lat=slice(20,-15),lon=slice(160,280))
EPT2_hou = np.nanmean(EPT2_hou,axis=(1,2))
EPT2_hou = bzh(EPT2_hou)

sst23121 = (sst2+sst3)/2-(sst1+sst12)/2
sst23121_nonan = np.nan_to_num(sst23121, nan=-999)
r_sst23121 = np.zeros((len(lat),len(lon)))
p_sst23121 = np.zeros((len(lat),len(lon)))
for i in range(len(lat)):
    for j in range(len(lon)):
        r_sst23121[i,j],p_sst23121[i,j] = pearsonr(ja,sst23121_nonan[:,i,j])
r_sst23121_90 = np.where(np.abs(p_sst23121) < 0.1, r_sst23121, np.nan)
r_sst23121_90 = xr.DataArray(data=r_sst23121_90,coords={ 'lat': np.arange(89,-89,-2), 'lon': np.arange(0,360,2)},dims=[ 'lat','lon'])
sst_23121 = xr.DataArray(data=sst23121,coords={ 'year': np.arange(2013,2024+1,1),'lat': np.arange(89,-89,-2), 'lon': np.arange(0,360,2)},dims=[ 'year','lat', 'lon'])
SST_23121 = sst_23121 * r_sst23121_90.broadcast_like(sst_23121)
coslat1 = np.cos(np.deg2rad(SST_23121.coords['lat'].values))
wgts1 = np.sqrt(coslat1)[..., np.newaxis]
SST_23121_weighted = SST_23121*wgts1
EPT3_hou = SST_23121_weighted.sel(lat=slice(20,-15),lon=slice(160,280))
EPT3_hou = np.nanmean(EPT3_hou,axis=(1,2))
EPT3_hou = bzh(EPT3_hou)

pre_ja_lead0_hou=0.386*EPT0_hou
pre_ja_lead1_hou=0.386*EPT1_hou
pre_ja_lead2_hou=0.436*EPT2_hou
pre_ja_lead3_hou=0.406*EPT3_hou

#910月——————————————————————————————————————————————————————————————————————————————————————
data = xr.open_dataset(r"D:\yan1\data\slp.nc") 
lon = data['lon']
lat = data['lat']

slp3 = data['prmsl'].loc[data.time.dt.month.isin([3])].loc['2013':'2024'].values
slp4 = data['prmsl'].loc[data.time.dt.month.isin([4])].loc['2013':'2024'].values
slp5 = data['prmsl'].loc[data.time.dt.month.isin([5])].loc['2013':'2024'].values
slp6 = data['prmsl'].loc[data.time.dt.month.isin([6])].loc['2013':'2024'].values
slp7 = data['prmsl'].loc[data.time.dt.month.isin([7])].loc['2013':'2024'].values
slp8 = data['prmsl'].loc[data.time.dt.month.isin([8])].loc['2013':'2024'].values

slp86 = slp8-slp6
r_slp86 = np.zeros((len(lat),len(lon)))
p_slp86 = np.zeros((len(lat),len(lon)))
for i in range(len(lat)):
    for j in range(len(lon)):
        r_slp86[i,j],p_slp86[i,j] = pearsonr(so,slp86[:,i,j])
r_slp86_90 = np.where(np.abs(p_slp86) < 0.1, r_slp86, np.nan)
r_slp86_90 = xr.DataArray(data=r_slp86_90,coords={ 'lat': np.arange(-90,91,1), 'lon': np.arange(0,360,1)},dims=[ 'lat','lon'])
slp86 = xr.DataArray(data=slp86,coords={ 'year': np.arange(2013,2024+1,1),'lat': np.arange(-90,91,1), 'lon': np.arange(0,360,1)},dims=[ 'year','lat', 'lon'])
SLP86 = slp86 * r_slp86_90.broadcast_like(slp86)
coslat1 = np.cos(np.deg2rad(SLP86.coords['lat'].values))
wgts1 = np.sqrt(coslat1)[..., np.newaxis]
SLP86_weighted = SLP86*wgts1
EPH0_hou = SLP86_weighted.sel(lat=slice(-25,10),lon=slice(180,280))
EPH0_hou = np.nanmean(EPH0_hou,axis=(1,2))
EPH0_hou = bzh(EPH0_hou)

slp75 = slp7-slp5
r_slp75 = np.zeros((len(lat),len(lon)))
p_slp75 = np.zeros((len(lat),len(lon)))
for i in range(len(lat)):
    for j in range(len(lon)):
        r_slp75[i,j],p_slp75[i,j] = pearsonr(so,slp75[:,i,j])
r_slp75_90 = np.where(np.abs(p_slp75) < 0.1, r_slp75, np.nan)
r_slp75_90 = xr.DataArray(data=r_slp75_90,coords={ 'lat': np.arange(-90,91,1), 'lon': np.arange(0,360,1)},dims=[ 'lat','lon'])
slp75 = xr.DataArray(data=slp75,coords={ 'year': np.arange(2013,2024+1,1),'lat': np.arange(-90,91,1), 'lon': np.arange(0,360,1)},dims=[ 'year','lat', 'lon'])
SLP75 = slp75 * r_slp75_90.broadcast_like(slp75)
coslat1 = np.cos(np.deg2rad(SLP75.coords['lat'].values))
wgts1 = np.sqrt(coslat1)[..., np.newaxis]
SLP75_weighted = SLP75*wgts1
EPH1_hou = SLP75_weighted.sel(lat=slice(-25,10),lon=slice(180,280))
EPH1_hou = np.nanmean(EPH1_hou,axis=(1,2))
EPH1_hou = bzh(EPH1_hou)

slp64 = slp6-slp4
r_slp64 = np.zeros((len(lat),len(lon)))
p_slp64 = np.zeros((len(lat),len(lon)))
for i in range(len(lat)):
    for j in range(len(lon)):
        r_slp64[i,j],p_slp64[i,j] = pearsonr(so,slp64[:,i,j])
r_slp64_90 = np.where(np.abs(p_slp64) < 0.2, r_slp64, np.nan)
r_slp64_90 = xr.DataArray(data=r_slp64_90,coords={ 'lat': np.arange(-90,91,1), 'lon': np.arange(0,360,1)},dims=[ 'lat','lon'])
slp64 = xr.DataArray(data=slp64,coords={ 'year': np.arange(2013,2024+1,1),'lat': np.arange(-90,91,1), 'lon': np.arange(0,360,1)},dims=[ 'year','lat', 'lon'])
SLP64 = slp64 * r_slp64_90.broadcast_like(slp64)
coslat1 = np.cos(np.deg2rad(SLP64.coords['lat'].values))
wgts1 = np.sqrt(coslat1)[..., np.newaxis]
SLP64_weighted = SLP64*wgts1
EPH2_hou = SLP64_weighted.sel(lat=slice(-25,10),lon=slice(180,280))
EPH2_hou = np.nanmean(EPH2_hou,axis=(1,2))
EPH2_hou = bzh(EPH2_hou)

slp53 = slp5-slp3
r_slp53 = np.zeros((len(lat),len(lon)))
p_slp53 = np.zeros((len(lat),len(lon)))
for i in range(len(lat)):
    for j in range(len(lon)):
        r_slp53[i,j],p_slp53[i,j] = pearsonr(so,slp53[:,i,j])
r_slp53_90 = np.where(np.abs(p_slp53) < 0.1, r_slp53, np.nan)
r_slp53_90 = xr.DataArray(data=r_slp53_90,coords={ 'lat': np.arange(-90,91,1), 'lon': np.arange(0,360,1)},dims=[ 'lat','lon'])
slp53 = xr.DataArray(data=slp53,coords={ 'year': np.arange(2013,2024+1,1),'lat': np.arange(-90,91,1), 'lon': np.arange(0,360,1)},dims=[ 'year','lat', 'lon'])
SLP53 = slp53 * r_slp53_90.broadcast_like(slp53)
coslat1 = np.cos(np.deg2rad(SLP53.coords['lat'].values))
wgts1 = np.sqrt(coslat1)[..., np.newaxis]
SLP53_weighted = SLP53*wgts1
EPH3_hou = SLP53_weighted.sel(lat=slice(-25,10),lon=slice(180,280))
EPH3_hou = np.nanmean(EPH3_hou,axis=(1,2))
EPH3_hou = bzh(EPH3_hou)

slp78 = (slp7+slp8)/2
slp78_nonan = np.nan_to_num(slp78, nan=-999)
r_slp78 = np.zeros((len(lat),len(lon)))
p_slp78 = np.zeros((len(lat),len(lon)))
for i in range(len(lat)):
    for j in range(len(lon)):
        r_slp78[i,j],p_slp78[i,j] = pearsonr(so,slp78_nonan[:,i,j])
r_slp78_90 = np.where(np.abs(p_slp78) < 0.1, r_slp78, np.nan)
r_slp78_90 = xr.DataArray(data=r_slp78_90,coords={ 'lat': np.arange(-90,91,1), 'lon': np.arange(0,360,1)},dims=[ 'lat','lon'])
slp_78 = xr.DataArray(data=slp78,coords={ 'year': np.arange(2013,2024+1,1),'lat': np.arange(-90,91,1), 'lon': np.arange(0,360,1)},dims=[ 'year','lat', 'lon'])
SLP_78 = slp_78 * r_slp78_90.broadcast_like(slp_78)
coslat1 = np.cos(np.deg2rad(SLP_78.coords['lat'].values))
wgts1 = np.sqrt(coslat1)[..., np.newaxis]
SLP_78_weighted = SLP_78*wgts1
WCPH0_hou = SLP_78_weighted.sel(lat=slice(-40,40),lon=slice(80,230))
WCPH0_hou = np.nanmean(WCPH0_hou,axis=(1,2))
WCPH0_hou = bzh(WCPH0_hou)

slp67 = (slp6+slp7)/2
slp67_nonan = np.nan_to_num(slp67, nan=-999)
r_slp67 = np.zeros((len(lat),len(lon)))
p_slp67 = np.zeros((len(lat),len(lon)))
for i in range(len(lat)):
    for j in range(len(lon)):
        r_slp67[i,j],p_slp67[i,j] = pearsonr(so,slp67_nonan[:,i,j])
r_slp67_90 = np.where(np.abs(p_slp67) < 0.1, r_slp67, np.nan)
r_slp67_90 = xr.DataArray(data=r_slp67_90,coords={ 'lat': np.arange(-90,91,1), 'lon': np.arange(0,360,1)},dims=[ 'lat','lon'])
slp_67 = xr.DataArray(data=slp67,coords={ 'year': np.arange(2013,2024+1,1),'lat': np.arange(-90,91,1), 'lon': np.arange(0,360,1)},dims=[ 'year','lat', 'lon'])
SLP_67 = slp_67 * r_slp67_90.broadcast_like(slp_67)
coslat1 = np.cos(np.deg2rad(SLP_67.coords['lat'].values))
wgts1 = np.sqrt(coslat1)[..., np.newaxis]
SLP_67_weighted = SLP_67*wgts1
WCPH1_hou = SLP_67_weighted.sel(lat=slice(-40,40),lon=slice(80,230))
WCPH1_hou = np.nanmean(WCPH1_hou,axis=(1,2))
WCPH1_hou = bzh(WCPH1_hou)

slp56 = (slp5+slp6)/2
slp56_nonan = np.nan_to_num(slp56, nan=-999)
r_slp56 = np.zeros((len(lat),len(lon)))
p_slp56 = np.zeros((len(lat),len(lon)))
for i in range(len(lat)):
    for j in range(len(lon)):
        r_slp56[i,j],p_slp56[i,j] = pearsonr(so,slp56_nonan[:,i,j])
r_slp56_90 = np.where(np.abs(p_slp56) < 0.1, r_slp56, np.nan)
r_slp56_90 = xr.DataArray(data=r_slp56_90,coords={ 'lat': np.arange(-90,91,1), 'lon': np.arange(0,360,1)},dims=[ 'lat','lon'])
slp_56 = xr.DataArray(data=slp56,coords={ 'year': np.arange(2013,2024+1,1),'lat': np.arange(-90,91,1), 'lon': np.arange(0,360,1)},dims=[ 'year','lat', 'lon'])
SLP_56 = slp_56 * r_slp56_90.broadcast_like(slp_56)
coslat1 = np.cos(np.deg2rad(SLP_56.coords['lat'].values))
wgts1 = np.sqrt(coslat1)[..., np.newaxis]
SLP_56_weighted = SLP_56*wgts1
WCPH2_hou = SLP_56_weighted.sel(lat=slice(-40,40),lon=slice(80,230))
WCPH2_hou = np.nanmean(WCPH2_hou,axis=(1,2))
WCPH2_hou = bzh(WCPH2_hou)

slp45 = (slp4+slp5)/2
slp45_nonan = np.nan_to_num(slp45, nan=-999)
r_slp45 = np.zeros((len(lat),len(lon)))
p_slp45 = np.zeros((len(lat),len(lon)))
for i in range(len(lat)):
    for j in range(len(lon)):
        r_slp45[i,j],p_slp45[i,j] = pearsonr(so,slp45_nonan[:,i,j])
r_slp45_90 = np.where(np.abs(p_slp45) < 0.1, r_slp45, np.nan)
r_slp45_90 = xr.DataArray(data=r_slp45_90,coords={ 'lat': np.arange(-90,91,1), 'lon': np.arange(0,360,1)},dims=[ 'lat','lon'])
slp_45 = xr.DataArray(data=slp45,coords={ 'year': np.arange(2013,2024+1,1),'lat': np.arange(-90,91,1), 'lon': np.arange(0,360,1)},dims=[ 'year','lat', 'lon'])
SLP_45 = slp_45 * r_slp45_90.broadcast_like(slp_45)
coslat1 = np.cos(np.deg2rad(SLP_45.coords['lat'].values))
wgts1 = np.sqrt(coslat1)[..., np.newaxis]
SLP_45_weighted = SLP_45*wgts1
WCPH3_hou = SLP_45_weighted.sel(lat=slice(-40,40),lon=slice(80,230))
WCPH3_hou = np.nanmean(WCPH3_hou,axis=(1,2))
WCPH3_hou = bzh(WCPH3_hou)

pre_so_lead0_hou=0.574*WCPH0_hou+0.33*EPH0_hou
pre_so_lead1_hou=0.523*WCPH1_hou+0.09*EPH1_hou
pre_so_lead2_hou=0.586*WCPH2_hou+0.045*EPH2_hou
pre_so_lead3_hou=0.504*WCPH3_hou+0.183*EPH3_hou

pre_jjaso_lead0_hou=pre_june_lead0_hou + pre_ja_lead0_hou + pre_so_lead0_hou
pre_jjaso_lead1_hou=pre_june_lead1_hou + pre_ja_lead1_hou + pre_so_lead1_hou
pre_jjaso_lead2_hou=pre_june_lead2_hou + pre_ja_lead2_hou + pre_so_lead2_hou
pre_jjaso_lead3_hou=pre_june_lead3_hou + pre_ja_lead3_hou + pre_so_lead3_hou

## ===========================================================================
## 新增内容：构造第四行(JJASO mix)的观测值与预测值 (6月lead0+78月lead1+910月lead3)
## ===========================================================================
# 拼接 6月lead0 + 78月lead1 + 910月lead3 的预测数据 (训练期和独立预测期)
pre_jjaso_mix_qian = pre_june_lead0_qian + pre_ja_lead1_qian + pre_so_lead3_qian
pre_jjaso_mix_hou = pre_june_lead0_hou + pre_ja_lead1_hou + pre_so_lead3_hou

## 拼接所有的完整序列————————————————————————————————————————————————————
pre_june_lead0 = np.concatenate([pre_june_lead0_qian, pre_june_lead0_hou])
pre_june_lead1 = np.concatenate([pre_june_lead1_qian, pre_june_lead1_hou])
pre_june_lead2 = np.concatenate([pre_june_lead2_qian, pre_june_lead2_hou])
pre_june_lead3 = np.concatenate([pre_june_lead3_qian, pre_june_lead3_hou])

pre_ja_lead0 = np.concatenate([pre_ja_lead0_qian, pre_ja_lead0_hou])
pre_ja_lead1 = np.concatenate([pre_ja_lead1_qian, pre_ja_lead1_hou])
pre_ja_lead2 = np.concatenate([pre_ja_lead2_qian, pre_ja_lead2_hou])
pre_ja_lead3 = np.concatenate([pre_ja_lead3_qian, pre_ja_lead3_hou])

pre_so_lead0 = np.concatenate([pre_so_lead0_qian, pre_so_lead0_hou])
pre_so_lead1 = np.concatenate([pre_so_lead1_qian, pre_so_lead1_hou])
pre_so_lead2 = np.concatenate([pre_so_lead2_qian, pre_so_lead2_hou])
pre_so_lead3 = np.concatenate([pre_so_lead3_qian, pre_so_lead3_hou])

# 新增 JJASO 预测混合拼接序列
pre_jjaso_mix = np.concatenate([pre_jjaso_mix_qian, pre_jjaso_mix_hou])

obs_june = np.concatenate([june_obs_qian, june_obs_hou])
obs_ja = np.concatenate([ja_obs_qian, ja_obs_hou])
obs_so = np.concatenate([so_obs_qian, so_obs_hou])
# 新增 JJASO 观测序列拼接 (6-10月总和的标准化)
obs_jjaso = np.concatenate([jjaso_obs_qian, jjaso_obs_hou])

# ==========================================
# 3. 整合数据结构 (适配新的拼接变量)
# ==========================================
obs_1 = obs_june
obs_2 = obs_ja
obs_3 = obs_so
obs_4 = obs_jjaso

pe_1 = [pre_june_lead0, pre_june_lead1, pre_june_lead2, pre_june_lead3]
pe_2 = [pre_ja_lead0, pre_ja_lead1, pre_ja_lead2, pre_ja_lead3]
pe_3 = [pre_so_lead0, pre_so_lead1, pre_so_lead2, pre_so_lead3]
pe_4 = pre_jjaso_mix

# 统一的时间轴 (1979 - 2024)
time = range(1979, 2024 + 1, 1)

# ==========================================
# 4. 绘图设置与画图函数 (4行1列)
# ==========================================
mpl.rcParams["font.family"] = 'Times New Roman'
mpl.rcParams["mathtext.fontset"] = 'cm'
plt.rcParams['axes.unicode_minus'] = False
mpl.rcParams["axes.linewidth"] = 1
mpl.rcParams["font.size"] = 18 

# 创建画布：4行 x 1列 (调整高度以容纳第四行)
fig, axes = plt.subplots(4, 1, figsize=(15, 24)) 
plt.subplots_adjust(hspace=0.35) # 调整行距

# 绘图核心函数 (增加 y_min 和 y_max 参数来控制 y 轴范围)
def plot_subplot(ax, obs, pe_data, title, formula_text=None, y_min=-3.5, y_max=3.5):
    # 边框加粗
    for spine in ax.spines.values():
        spine.set_linewidth(2)
        
    # 背景红条 (独立预测期 2013及以后)
    ax.axvspan(2013, 2030, color='red', alpha=0.07)
    
    # 绘制观测条形图
    ax.bar(time, obs, label='Observation', color='gray')
    
    # 绘制预测折线图
    ax.plot(time[:35], pe_data[:35], label='PEM Simulation', linewidth=2.5, color='blue', marker='*', markersize=8)
    ax.plot(time[34:], pe_data[34:], label='PEM Independent Forecast', linewidth=2.5, color='red', linestyle='-', marker='*', markersize=8)
    
    # 计算指标
    tcc_pe_h = compute_temporal_correlation(obs[:34], pe_data[:34])
    tcc_pe_p = compute_temporal_correlation(obs[34:], pe_data[34:])
    
    msss_pe_h = calculate_msss(obs[:34], pe_data[:34])
    msss_pe_p = calculate_msss(obs[34:], pe_data[34:])
    
    # 添加统计文本 (蓝色代表拟合期，红色代表独立预测期)
    text_y1 = 0.85
    ax.text(0.28, text_y1, f"TCC={tcc_pe_h:.2f}", transform=ax.transAxes, fontsize=24, color='blue', fontweight='bold')
    ax.text(0.42, text_y1, f"MSSS={msss_pe_h:.2f}", transform=ax.transAxes, fontsize=24, color='blue', fontweight='bold')
    
    text_y2 = 0.85
    ax.text(0.70, text_y2, f"TCC={tcc_pe_p:.2f}", transform=ax.transAxes, fontsize=24, color='red', fontweight='bold')
    ax.text(0.84, text_y2, f"MSSS={msss_pe_p:.2f}", transform=ax.transAxes, fontsize=24, color='red', fontweight='bold')

    # 添加特定公式文本
    if formula_text:
        lines = formula_text.split('\n')
        # 根据不同的 y 轴下限动态调整公式文字的 y 坐标
        text_y_pos = y_min + 0.7 
        for i, line in enumerate(lines):
            ax.text(1979, text_y_pos, line, fontsize=24, color='black')

    # 坐标轴与网格设置
    ax.axhline(y=0, c='k', linewidth=0.8, linestyle='-')
    ax.set_xlim(1978, 2025)
    ax.set_xticks(np.arange(1980, 2025, 5)) 
    
    # 设置动态的 y 轴范围
    ax.set_ylim(y_min, y_max)
    ax.set_yticks(np.arange(int(np.ceil(y_min)), int(np.floor(y_max)) + 1, 1))
    
    ax.set_title(title, fontsize=30, loc='left', pad=15, fontweight="bold")

    ax.grid(axis='x', linestyle='--', alpha=0.7)
    ax.tick_params(axis='both', which='major', labelsize=20)
    
    return ax

# ==========================================
# 5. 画图 
# ==========================================
# 设置对应的标题
titles = [
    '(a) AIRI_June', 
    '(b) AIRI_JA',
    '(c) AIRI_SO',
    '(d) AIRI_JJASO'
]

# 对应的 0m_lead 公式 (加入了图d的综合公式)
formulas = [
    'Pre_June = 0.56 × NPT',
    'Pre_JA = 0.39 × EPT',
    'Pre_SO = 0.57×WCPH + 0.33×EPH',
    'Pre_JJASO = Pre_June(lead0) + Pre_JA(lead1) + Pre_SO(lead3)'
]

# 第一行: June (0m_lead)
plot_subplot(axes[0], obs_1, pe_1[0], titles[0], formulas[0], y_min=-3.5, y_max=3.5)

# 第二行: Jul & Aug (0m_lead)
plot_subplot(axes[1], obs_2, pe_2[0], titles[1], formulas[1], y_min=-3.5, y_max=3.5)

# 第三行: Sep & Oct (0m_lead)
plot_subplot(axes[2], obs_3, pe_3[0], titles[2], formulas[2], y_min=-3.5, y_max=3.5)

# 第四行: 新增的 JJASO (6月lead0 + 78月lead1 + 910月lead3)，y轴范围设置为 -4 到 4
plot_subplot(axes[3], obs_4, pe_4, titles[3], formulas[3], y_min=-4.0, y_max=4.0)

# 全局图例提取 (放置在最底端，居中显示)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.05), 
           ncol=3, fontsize=26, frameon=False)

plt.tight_layout()
# 额外给底部的全局图例留出足够空间
plt.subplots_adjust(bottom=0.07) 
plt.show()