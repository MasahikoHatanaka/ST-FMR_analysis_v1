# %% [markdown]
# # setting

# %%
# # import
import pandas as pd
import numpy as np
import scipy.optimize
import matplotlib.pyplot as plt
import csv
import os
import matplotlib.cm as cm
import openpyxl as px
import pprint
import glob
import math
import warnings
import matplotlib.ticker as ticker
from statistics import mean, median,variance,stdev
from natsort import natsorted
import re

#%matplotlib inline
plt.rcParams['font.family'] = 'Arial' #全体のフォントを設定
plt.rcParams['font.size'] = 25 #フォントサイズを設定
plt.rcParams['axes.linewidth'] = 2.5 #軸の太さを設定。目盛りは変わらない
plt.rcParams['xtick.labelsize'] = 25 # 横軸のフォントサイズ
plt.rcParams['ytick.labelsize'] = 25 # 縦軸のフォントサイズ
plt.rcParams['xtick.direction']='in'
plt.rcParams['ytick.direction']='in'
plt.rcParams['xtick.top']='True'
plt.rcParams['ytick.right']='True'
plt.rcParams['xtick.major.width']=2.5
plt.rcParams['ytick.major.width']=2.5
plt.rcParams['xtick.major.size']=7
plt.rcParams['ytick.major.size']=7
plt.rcParams['xtick.minor.visible']='True'
plt.rcParams['xtick.minor.width']=2.5
plt.rcParams['ytick.minor.width']=2.5
plt.rcParams['xtick.minor.size']=4
plt.rcParams['ytick.minor.size']=4
#plt.rcParams['figure.figsize'] = 7,7
# plt.rcParams['figure.figsize'] = 10,28

# %%
# setting
top_level_dir_path = os.getcwd()
#==============================
paths = map(os.path.abspath, glob.glob(top_level_dir_path + '/**', recursive=False))
#==============================
paths = filter(os.path.isdir, paths)
paths = sorted(paths)
print(paths)

#%%
# thickness
#==============================
v = 0.05  # speed of shutter (mm/s)
rate = 5/156  # sputtering rate (nm/s)
x_sub = 17  # size of substrate # 10 or 17 or 20 (mm)
x_0nm = 0  # range of 0nm (mm)
dist_bar = 0.6  # distance between bars (mm)
num_bar = 27  # number of bars
x_bar_max = 7.8+8.5  # position of  right　end  bar
time = 340 # sputtering time (s)
#==============================

# other parameters
#==============================
l = 135 # length of bar
FM = 'Co'
Ms = 1.25  # Co
t2 = 10 # thickness of the NM fixed layer of a trilayer
theta = 45*np.pi/180 # angle of magnetic field

titles=-23
start=-2
#end=-1
#==============================
print(paths[0][start:])
print(paths[0][titles:])
slope =  rate*dist_bar/v
intercept = rate*time-slope*(num_bar)-rate*(x_sub-x_bar_max)/v

# signal
#==============================
half=500
plotnum=half*2
#==============================

# frequency
#==============================
JH_Frenum = 1
JH_Freini = 12 # 周波数初期値
JH_Frestep = 1
#==============================

# fig
#==============================
x_name = "$t_{}$ (nm)"
#==============================

# %% [markdown]
# # thickness

# %%
# ==============================================================
R_dir_path = r"C:\Users\masah\Desktop\exp_stfmr_0613\sample_Ti(10)_Pt(2)_Co(t)"
#r_dir_path = r"C:\Users\masah\Desktop\exp2\20250430\sample_Ti(10)_Pt(t)_Co(5)\ref_Ti(10)_Pt(5)_Co(5)"
tPt = [1.5]
deltat = 0.5
# deltat = -rate*dist_bar/v*0
#==============================================================
pathR = map(os.path.abspath, glob.glob(R_dir_path + '/**', recursive=False))
pathR = sorted(pathR)
#pathr = map(os.path.abspath, glob.glob(r_dir_path + '/**', recursive=False))
#pathr = sorted(pathr)
pathR = [p for p in pathR if not p.endswith('STFMR_sample.py')]
print(pathR)
#print(pathr)


#%%
thickness =[]
R = []
r = []
Fontsize = 9

for i, p in enumerate(pathR):
    foldername = str(pathR[i])
    filename = sorted(glob.glob(foldername + '/*csv'))
    num = int(pathR[i][start:])
    if num%5==0:
        thickness_i = (num+0.5)*slope+intercept+deltat
    else:
        thickness_i = num*slope+intercept+deltat
    thickness_i = num*slope+intercept+deltat
    thickness.append(thickness_i)
    print("num = "+str(num), "thickness = "+str(thickness_i))

#%%つかわない   
    dfR = pd.read_csv(pathR[i], skiprows=8)
    def VI(I,a,b):
        return a*I + b
    I = dfR['I_dc(A)']
    V = dfR['V(V)']
    para_ini = [100, 0]
    popt, pcov = scipy.optimize.curve_fit(VI,I, V, para_ini)
    fitting = VI(I,popt[0],popt[1])
    
    R_i = popt[0]
    R.append(R_i)
    
    print("num = "+str(pathR[i][-6:-4]), "thickness = "+ str(thickness_i))

plt.plot(thickness,R,marker='o',linewidth=0)
plt.title('Ti(10)Pt(2)Co(t)')
plt.xlabel('$t_{Co}$ (nm)')
plt.ylabel('R (Ω)')

plt.show()
R_data=pd.DataFrame(thickness,R)
R_data.to_csv('C:/Users/masah/Desktop/exp2/20250430/sample_Ti(10)_Pt(2)_Co(t)'+'/R.csv')


# %% [markdown]
# # signals
# %% [markdown]
# # ST-FMR signals
#%%
thickness=[]
for i, p in enumerate(paths):
    #============================== 
    try:
        t = (int(paths[i][start:].strip().replace('\r', '')))*slope+intercept + deltat
    except ValueError:
        print(f"Warning: Could not convert {paths[i][start:]} to integer, skipping...")
        continue
    if t<=0:
        t = 0
    #print(t,paths[i][start:])
    print(t)
    t_FM = t
    t_NM = 2 + t2
    #==============================
    title = str(paths[i][-11:])
    print(title)
    foldername = title
    filename = sorted(glob.glob(str(paths[i]) +'/data' + '/**mW_.csv'))
    filename = natsorted(filename)
    
    thickness.append(t)
    result = []
    frequency = []
    hr_nn, hr_pp, hr = [], [], []
    w_nn, w_pp = [], []
    s_nn, s_pp = [], []
    a_nn, a_pp = [], []
    saratio_nn, saratio_pp, saratio = [], [], []
    ResultForSaving = pd.DataFrame({
        "thickness": [],
        "frequency_n": [],
        "Hres_n": [],
        "Vs_n": [],
        "Va_n": [],
        "w_n": [],
        "c_n": [],
        "d_n": [],
        "Hres_p": [],
        "Vs_p": [],
        "Va_p": [],
        "w_p": [],
        "c_p": [],
        "d_p": []
    })
    SygnalsForFitting = pd.DataFrame({
    })
    frequency.append("fre")
    wb = px.Workbook() #excelのワークブックを作成
    result.append(["thickness", "frequency_n", "Hres_n", "Vs_n", "Va_n", "w_n", "c_n", "d_n", "Hres_p", "Vs_p", "Va_p", "w_p", "c_p", "d_p"])
    fig = plt.figure(figsize=(8, 4))
    
    for j, file in enumerate(filename):
        filepath = file
        df = pd.read_table(filepath,header=12, sep=',')
        fre = df['frequency(GHz)'][0]
        frequency.append(float(fre))

        # 全範囲
        x = df['magnetic field(mT)'][1:plotnum]
        y = df['Vol(V)'][1:plotnum]
        ##### negative ###########################################################################
        # fitting range
        x_n = df['magnetic field(mT)'][2:half-15]
        y_n = df['Vol(V)'][2:half-15]
        # fitting function
        def fitfunc_n(h_n, hr_n, s_n, a_n, w_n, c_n, d_n):
            return s_n*w_n**2/((h_n-hr_n)**2+w_n**2)+a_n*w_n*(h_n-hr_n)/((h_n-hr_n)**2+w_n**2)+c_n*h_n+d_n
        para_ini_n = [-100, 1.0, 0, 1, 1.0, 1.0]
        ### parameters ###
        para_bounds_n = ((-1000, -100,-100, 0, -10, -10),(0, 100,100, 100, 10, 10))
        para_opt_n, cov = scipy.optimize.curve_fit(fitfunc_n, x_n, y_n, para_ini_n, bounds=para_bounds_n)  # フィッティングパラメータの最適化
        
        ##### positive ###########################################################################
        x_p = df['magnetic field(mT)'][half+15:plotnum-2]
        y_p = df['Vol(V)'][half+15:plotnum-2]
        # fitting function 
        def fitfunc_p(h_p, hr_p, s_p, a_p, w_p, c_p, d_p):
            return s_p*w_p**2/((h_p-hr_p)**2+w_p**2) + a_p*w_p*(h_p-hr_p)/((h_p-hr_p)**2+w_p**2)+c_p*h_p+d_p
        para_ini_p = [100, -1.0, 0, 1, 1.0, 1.0]
        ### parameters ###
        para_bounds_p = ((0, -100,-100, 0, -10, -10),(1000, 100,100, 100, 10, 1))
        para_opt_p, cov = scipy.optimize.curve_fit(fitfunc_p, x_p, y_p, para_ini_p,bounds=para_bounds_p)  # フィッティングパラメータの最適化
        
        ##### プロット ###########################################################################
        # 全範囲のプロット
        #plt.subplot(4, 5, i + 1)
        #plt.plot(x, y, marker=".", color="Gray")
        # for plot_negative
        hr_n = para_opt_n[0]
        s_n = para_opt_n[1]
        a_n = para_opt_n[2]
        w_n = para_opt_n[3]
        c_n = para_opt_n[4]
        d_n = para_opt_n[5]
        h_n = np.arange(min(x_n) - 1, max(x_n) + 1, 0.1)
        fit_n = s_n*w_n**2/((h_n-hr_n)**2+w_n**2)+a_n*w_n*(h_n-hr_n)/((h_n-hr_n)**2+w_n**2)
        #plt.plot(h_n, f_n, color='red', linewidth=2.0)
        # for plot positive
        hr_p = para_opt_p[0]
        s_p = para_opt_p[1]
        a_p = para_opt_p[2]
        w_p = para_opt_p[3]
        c_p = para_opt_p[4]
        d_p = para_opt_p[5]
        h_p = np.arange(min(x_p) - 1, max(x_p) + 1, 0.1)
        fit_p = s_p*w_p**2/((h_p-hr_p)**2+w_p**2)+a_p*w_p*(h_p-hr_p)/((h_p-hr_p)**2+w_p**2)
        
        #plt.plot(h_p, f_p, color='red', linewidth=2.0, label='Fitted curve')
        #plt.plot(h_p, f_p, color='red', linewidth=2.0)
        #シグナルをexcelに保存
        # sheet1 = wb.create_sheet(title=fre+"GHz")
        # def write_list_1d(sheet, l, start_row, start_col):
        #     for i, val in enumerate(l):
        #         sheet.cell(row=start_row + i,column=start_col).value = val
        # def write_list_2d(sheet, l_2d, start_row, start_col):
        #     for i, l in enumerate(l_2d):
        #         write_list_1d(sheet, l, start_row , start_col + i)
        # signals = [x.values.tolist(), y.values.tolist(), h_n.tolist(), fit_n.tolist(),h_p.tolist(),fit_p.tolist()]
        # write_list_2d(sheet1, signals, 1,1)
        # sheet1.insert_rows(1)
        # write_list_2d(sheet1,[["x"],[ "y"], ["h_n"], ["f_n"], ["h_p"], ["f_p"]], 1,1)
        
        plt.plot(x_n, 10**6*(y_n-c_n*x_n-d_n), marker="o", color='None',markeredgecolor=cm.cool(j/len(filename)),alpha = 0.8, linewidth=0, markersize=3)
        plt.plot(x_p, 10**6*(y_p-c_p*x_p-d_p), marker="o", color='None',markeredgecolor=cm.cool(j/len(filename)),alpha = 0.8, linewidth=0, markersize=3)
#         plt.plot(x_p, 10**6*(y_p-c_p*x_p-d_p), marker="o", color=cm.cool(j/len(filename)),alpha = 0.5, linewidth=0)
        plt.plot(h_n, 10**6*fit_n, color=cm.cool(j/len(filename)), linewidth=1)
        plt.plot(h_p, 10**6*fit_p, color=cm.cool(j/len(filename)), linewidth=1)
        # プロット設定
#         plt.title(title, x=0.5,y=1.1)
        plt.xlabel('$μ_0H$ (mT)')
        plt.ylabel('$V_{DC}$ (μV)')
        plt.xlim(-300,300)
        # plt.ylim(-150,150)
        plt.xticks(np.linspace(-300,300,7))
        # plt.yticks(np.linspace(-100,100,3))
#         plt.yticks([-40,-20,0,20,40])
        plt.gca().xaxis.set_minor_locator(plt.MultipleLocator(50))
        # plt.gca().yaxis.set_minor_locator(plt.MultipleLocator(50))
        
        hr_nn.append(hr_n)
        hr_pp.append(hr_p)
        hr.append((hr_p-hr_n)/2)
        w_nn.append(w_n)
        w_pp.append(w_p)
        s_nn.append(s_n)
        a_nn.append(a_n)
        s_pp.append(s_p)
        a_pp.append(a_p)
        saratio_nn.append(s_n / a_n)
        saratio_pp.append(s_p / a_p)
        saratio.append((s_p/a_p-s_n/a_n)/2)
        
        result.append([t, fre, hr_n, s_n, a_n, w_n, c_n, d_n, hr_p, s_p, a_p, w_p, c_p, d_p])
        resultForSaving = pd.DataFrame({
            "thickness": [t],
            "frequency_n": [fre],
            "Hres_n": [hr_n],
            "Hres_p": [hr_p],
            "Vs_n": [s_n],
            "Vs_p": [s_p],
            "w_n": [w_n],
            "w_p": [w_p],
            "Va_n": [a_n],
            "Va_p": [a_p],
            "c_n": [c_n],
            "d_n": [d_n],           
            "c_p": [c_p],
            "d_p": [d_p]
        })
        ResultForSaving = pd.concat([ResultForSaving, resultForSaving])
    wb.save(str(paths[i]) + '/sygnals.xlsx')
#     plt.savefig(str(paths[i])  + "/signals.pdf")
    plt.savefig(str(paths[i])+'/V_DC.pdf',transparent=True,bbox_inches='tight')
    
    fig = plt.figure(figsize=(10, 8))
    #####  kittel negatigve ###################################################################################################################
    plt.subplot(2, 2, 1)
#     fig.suptitle(title)
    Fre = frequency[1:]
    # print(len(Fre),len(hr_n_fit))
    def fitfunc_kittel_n(h, Ms, Ha):
        return 1.761 * 100 / (2 * np.pi) * np.sqrt((h / 1000 + Ha) * (h / 1000 + Ms + Ha))
    para_ini_kittel_n = [-0.500,0]
    para_opt_kittel_n, cov = scipy.optimize.curve_fit(fitfunc_kittel_n, hr_nn, Fre, para_ini_kittel_n)  # フィッティングパラメータの最適化
    hr_n_fit = np.arange(min(hr_nn)*1.2, 0, 1)
    Ms_n = para_opt_kittel_n[0]
    plt.plot(hr_nn, Fre, marker="o", markersize=10, markeredgecolor="#4ea1d3",color="None", markeredgewidth=2)
    plt.plot(hr_n_fit, fitfunc_kittel_n(hr_n_fit,*para_opt_kittel_n), color='#4ea1d3', linewidth=2.5, label="Ms=" + str(round(Ms_n, 4)))
#     plt.title("kittel fitting")
#     plt.legend( loc="lower center")
#     plt.xlabel('resonance field (mT)')
#     plt.ylabel('frequency (GHz)')
#     plt.ylim(0, 13)
    #####  kittel positeve ###################################################################################################################
#     plt.subplot(3, 2, 2)
    # print(len(Fre),len(hr_n_fit))
    def fitfunc_kittel_p(h_p, Ms_p, Ha):
        return 1.761 * 100 / (2 * np.pi) * np.sqrt((h_p / 1000 + Ha) * (h_p / 1000 + Ms_p + Ha))
    para_ini_kittel_p = [0.500, 0]
    para_opt_kittel_p, cov = scipy.optimize.curve_fit(fitfunc_kittel_p, hr_pp, Fre, para_ini_kittel_p)  # フィッティングパラメータの最適化
    hr_p_fit = np.arange(0,max(hr_pp)*1.2, 1)
    Ms_p = para_opt_kittel_p[0]
    plt.plot(hr_pp, Fre, marker="o",markersize=12, markeredgecolor="#e85a71",color="None", markeredgewidth=2)
    plt.plot(hr_p_fit, fitfunc_kittel_p(hr_p_fit,*para_opt_kittel_p), color='#e85a71', linewidth=2.5, label="Ms=" + str(round(Ms_p, 4)))
    plt.title("kittel fitting")
    plt.legend(loc='lower right', fontsize=12)
    plt.xlabel('$H_{\mathrm{res}}$ (mT)')
    plt.ylabel('$f$ (GHz)')
#     plt.xlim(min(hr_nn)*1.2 ,max(hr_pp)*1.2)
    plt.xlim(0,max(hr_pp)*1.2)
    plt.ylim(0, 15)
#     plt.xticks(np.linspace(-200,200,5))
    plt.xticks(np.linspace(0,200,5))
    plt.yticks(np.linspace(0,15,4))
#         plt.yticks([-40,-20,0,20,40])
    plt.gca().xaxis.set_minor_locator(plt.MultipleLocator(50))
    plt.gca().xaxis.set_minor_locator(plt.MultipleLocator(50))
    plt.gca().yaxis.set_minor_locator(plt.MultipleLocator(2.5))
    plt.savefig(str(paths[i])+'/kittel.pdf',transparent=True,bbox_inches='tight')
    #####  line width_negative ###################################################################################################################
    plt.subplot(2, 2, 2)
    def fitfunc_line_n(x, a, b):
        return a*x+b
    para_ini_line_n = [2, 0.1]
    para_opt_line_n, cov = scipy.optimize.curve_fit(fitfunc_line_n, Fre, w_nn, para_ini_line_n)  # フィッティングパラメータの最適化
    a_n = para_opt_line_n[0]
    b_n = para_opt_line_n[1]
    gamma = 1.761 * 10 ** 11
    alpha_n = a_n * gamma / 2 / np.pi * 10 ** -12
    inhomo_width_n = b_n
    fre_fit = np.arange(0, 15, 0.5)
    w_n_fit = a_n * fre_fit + b_n
#     plt.plot(Fre, w_nn, marker="o",markersize=10, markeredgecolor="#4ea1d3",color="None", markeredgewidth=2)
#     plt.plot(fre_fit, w_n_fit, color="#4ea1d3", lw=2.5,label="alpha=" + str(round(alpha_n, 4)))
#     plt.title("line width")
#     plt.legend( loc='lower right')
    plt.xlabel('$f$ (GHz)')
    plt.ylabel('$W$ (mT)')
    #####  line width_positive ###################################################################################################################
#     plt.subplot(3, 2, 4)
    def fitfunc_line_p(x, a, b):
        return a * x + b
    para_ini_line_p = [2, 0.1]
    para_opt_line_p, cov = scipy.optimize.curve_fit(fitfunc_line_p, Fre, w_pp, para_ini_line_p)  # フィッティングパラメータの最適化
    a_p = para_opt_line_p[0]
    b_p = para_opt_line_p[1]
    alpha_p = a_p * gamma / 2 / np.pi * 10 ** -12
    inhomo_width_p = b_p
    fre_fit = np.arange(0, 15, 0.01)
    w_p_fit = a_p * fre_fit + b_p
    plt.plot(Fre, w_pp, marker="o",markersize=12, markeredgecolor="#e85a71",color="None", markeredgewidth=2)
    plt.plot(fre_fit, w_p_fit, color="#e85a71", lw =2.5, label="alpha=" + str(round(alpha_p, 4)))
    plt.xlim(0, 15)
    plt.ylim(0,31)
#     plt.ylim(0,max(w_pp)*1.5)
    plt.xticks(np.linspace(0,15,4))
    plt.yticks(np.linspace(0,30,4))
#         plt.yticks([-40,-20,0,20,40])
    plt.gca().xaxis.set_minor_locator(plt.MultipleLocator(2.5))
    plt.gca().yaxis.set_minor_locator(plt.MultipleLocator(5))
    plt.title("line width")
#     plt.legend( loc='lower right', fontsize=12)
    plt.xlabel('frequency (GHz)')
    plt.ylabel('line width (mT)')

    #####  s/a プロット ###################################################################################################################
    plt.subplot(2, 2, 3)
    plt.plot(Fre, saratio_nn, marker="o",markersize=10, markeredgecolor="#4ea1d3",color="None", markeredgewidth=2)
    plt.plot(Fre, saratio_pp, marker="o",markersize=10, markeredgecolor="#e85a71",color="None", markeredgewidth=2)
    plt.xlim(0,15)
#     plt.title("S/A")
    #plt.legend(loc='upper right')
    plt.xlabel('$f$ (GHz)')
    plt.ylabel('$S/A$')
    #plt.ylim(-0.5, 0.5)
    
    #####  ξFMRプロット ###################################################################################################################
    e = 1.602176
    hbar = 1.054571
    xi_FMR_n = []
    xi_FMR_p = []
    xi_FMR_n = np.array(saratio_nn)*e*Ms_n*t_FM*t_NM*(1/hbar)*np.sqrt(1+Ms_n*10**3/hr_nn)/10**3
    xi_FMR_n_average = np.mean(xi_FMR_n)
    xi_FMR_p = np.array(saratio_pp)*e*Ms_p*t_FM*t_NM*(1/hbar)*np.sqrt(1+Ms_p*10**3/hr_pp)/10**3
    xi_FMR_p_average = np.mean(xi_FMR_p)
    xi_FMR = np.array(saratio)*e*(Ms_p-Ms_n)/2*t_FM*t_NM*(1/hbar)*np.sqrt(1+(Ms_p-Ms_n)/2*10**3/hr)/10**3
    xi_FMR_average = np.mean(xi_FMR)
    plt.subplot(2, 2, 4)
    plt.plot(Fre, xi_FMR_n*1e2, marker="o",markersize=10,markeredgecolor="#4ea1d3", markeredgewidth=2, color='None')
    plt.plot(Fre, xi_FMR_p*1e2, marker="o",markersize=10, markeredgecolor="#e85a71", markeredgewidth=2, color='None')
    plt.plot(Fre, xi_FMR*1e2, marker="o", markersize=12, markeredgecolor="#454552", markeredgewidth=2, color='None')
    plt.axhline(y=xi_FMR_n_average*1e2, lw=2.5, color='#4ea1d3', label="xi_FMR=" + str(round(xi_FMR_n_average, 4)))
    plt.axhline(y=xi_FMR_p_average*1e2, lw=2.5, color='#e85a71', label="xi_FMR=" + str(round(xi_FMR_p_average, 4)))
    plt.axhline(y=xi_FMR_average*1e2, lw=2.5, color='#454552', label="xi_FMR=" + str(round(xi_FMR_average*1e2, 4)))
#     plt.title("xiFMR")
    #plt.legend( loc='lower center')
    plt.xlabel('$f$ (GHz)')
    plt.ylabel('$ξ_{\mathrm{FMR}}\,(× 10^{-2})$')
    plt.xlim(0,15)
    if FM == 'Py':
#         plt.ylim(0.0,0.1)
        plt.ylim(0,20)
    if FM == 'Ni':
        plt.ylim(0.0,0.5)
    plt.xticks(np.linspace(0,15,4))
    plt.yticks(np.linspace(0,20,3))
    plt.gca().xaxis.set_minor_locator(plt.MultipleLocator(2.5))
    plt.gca().yaxis.set_minor_locator(plt.MultipleLocator(5))
    plt.tight_layout()
    plt.subplots_adjust(top=0.9)
    plt.savefig(str(paths[i])+'/results.pdf',transparent=True,bbox_inches='tight')
    #plt.show()
    
    fitting_result = []
    fitting_result.append(
        ["Ms_n", "Ms_p", "xi_FMR_n_average", "xi_FMR_p_average", "xi_FMR_average", "alpha_n", "alpha_p", "inhomoH_n", "inhomoH_p"])
    fitting_result.append([Ms_n, xi_FMR_n_average, xi_FMR_p_average, xi_FMR_average, alpha_n, alpha_p, inhomo_width_n, inhomo_width_p])
    final_result = pd.DataFrame({
        "Ms_n": Ms_n,
        "Ms_p": Ms_p,
        "alpha_n": alpha_n,
        "alpha_p": alpha_p,
        "inhomo_width_n": inhomo_width_n,
        "inhomo_width_p": inhomo_width_p,
        "xi_FMR_n": xi_FMR_n,
        "xi_FMR_p": xi_FMR_p,
        "xi_FMR": xi_FMR
    })
    ResultForSaving_r = ResultForSaving.reset_index()
    FinalResultForSaving = pd.concat([ResultForSaving_r, final_result], axis=1)
    plt.show()
    ##結果とグラフの保存
#     plt.savefig(str(paths[i])+"/results.pdf")
    FinalResultForSaving.to_csv(str(paths[i]) + "/result.csv")
    



  

# %%
# サンプル番号と膜厚の対照表を表示


def plot_numbered_graphs(paths, thickness):
    # 各グラフタイプごとに1つのfigureを作成
    fig_signals = plt.figure(figsize=(15, 5 * ((len(paths) + 2) // 3)))
    fig_kittel = plt.figure(figsize=(15, 5 * ((len(paths) + 2) // 3)))
    fig_linewidth = plt.figure(figsize=(15, 5 * ((len(paths) + 2) // 3)))
    fig_sa_ratio = plt.figure(figsize=(15, 5 * ((len(paths) + 2) // 3)))
    fig_components = plt.figure(figsize=(15, 5 * ((len(paths) + 2) // 3)))
    fig_xi = plt.figure(figsize=(15, 5 * ((len(paths) + 2) // 3)))

    # 共通のスタイル設定
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.labelsize'] = 12
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['xtick.labelsize'] = 10
    plt.rcParams['ytick.labelsize'] = 10
    plt.rcParams['legend.fontsize'] = 10

    # サブプロット間の間隔を設定
    hspace = 0.4  # 縦方向の間隔
    wspace = 0.2  # 横方向の間隔

    # 各figureのサブプロット間隔を事前に設定
    for fig in [fig_signals, fig_kittel, fig_linewidth, fig_sa_ratio, fig_components, fig_xi]:
        fig.subplots_adjust(hspace=hspace, wspace=wspace)

    for i, path in enumerate(paths):
        title = os.path.basename(path)
        print(f"\n=== グラフ {i+1}: {title} ===")
        result_file = os.path.join(path, 'result.csv')
        if not os.path.exists(result_file):
            print(f"結果ファイルが見つかりません: {result_file}")
            continue
        
        df = pd.read_csv(result_file)
        row = i // 3
        col = i % 3

        # ST-FMR Signals (Vs_n, Va_n)
        ax = fig_signals.add_subplot(((len(paths) + 2) // 3), 3, i + 1)
        ax.plot(df['Hres_n'], df['Vs_n'], 'o-', label='Vs_n', markersize=4)
        ax.plot(df['Hres_n'], df['Va_n'], 'o-', label='Va_n', markersize=4)
        ax.set_title(f"ST-FMR Signals - $t_{{\\mathrm{{Co}}}} = {thickness[i]:.3f}$ nm", pad=15)
        ax.set_xlabel('$μ_0H$ (mT)')
        ax.set_ylabel('$V_{DC}$ (μV)')
        ax.set_xlim(-300, 300)
        ax.grid(True, which='both', ls='--', lw=0.5, alpha=0.7)
        ax.legend(loc='upper right', bbox_to_anchor=(1.0, 1.0), frameon=True, framealpha=0.8)

        # Kittel Fitting
        ax = fig_kittel.add_subplot(((len(paths) + 2) // 3), 3, i + 1)
        ax.plot(df['Hres_n'], df['frequency_n'], 'o-', label='Negative', markersize=4)
        ax.plot(df['Hres_p'], df['frequency_n'], 'o-', label='Positive', markersize=4)
        ax.set_title(f"Kittel Fitting - $t_{{\\mathrm{{Co}}}} = {thickness[i]:.3f}$ nm", pad=15)
        ax.set_xlabel('$H_{\\mathrm{res}}$ (mT)')
        ax.set_ylabel('$f$ (GHz)')
        ax.grid(True, which='both', ls='--', lw=0.5, alpha=0.7)
        ax.legend(loc='upper right', bbox_to_anchor=(1.0, 1.0), frameon=True, framealpha=0.8)

        # Line Width
        ax = fig_linewidth.add_subplot(((len(paths) + 2) // 3), 3, i + 1)
        ax.plot(df['frequency_n'], df['w_n'], 'o-', label='Negative', markersize=4)
        ax.plot(df['frequency_n'], df['w_p'], 'o-', label='Positive', markersize=4)
        ax.set_title(f"Line Width - $t_{{\\mathrm{{Co}}}} = {thickness[i]:.3f}$ nm", pad=15)
        ax.set_xlabel('$f$ (GHz)')
        ax.set_ylabel('$W$ (mT)')
        ax.grid(True, which='both', ls='--', lw=0.5, alpha=0.7)
        ax.legend(loc='upper right', bbox_to_anchor=(1.0, 1.0), frameon=True, framealpha=0.8)

        # S/A Ratio
        ax = fig_sa_ratio.add_subplot(((len(paths) + 2) // 3), 3, i + 1)
        sa_ratio_n = df['Vs_n'] / df['Va_n']
        sa_ratio_p = df['Vs_p'] / df['Va_p']
        ax.plot(df['frequency_n'], sa_ratio_n, 'o-', label='Negative', markersize=4)
        ax.plot(df['frequency_n'], sa_ratio_p, 'o-', label='Positive', markersize=4)
        ax.set_title(f"S/A Ratio - $t_{{\\mathrm{{Co}}}} = {thickness[i]:.3f}$ nm", pad=15)
        ax.set_xlabel('$f$ (GHz)')
        ax.set_ylabel('$S/A$')
        ax.grid(True, which='both', ls='--', lw=0.5, alpha=0.7)
        ax.legend(loc='upper right', bbox_to_anchor=(1.0, 1.0), frameon=True, framealpha=0.8)

        # S & A Components
        ax = fig_components.add_subplot(((len(paths) + 2) // 3), 3, i + 1)
        ax.plot(df['frequency_n'], df['Vs_n'], 'o-', label='S_n', markersize=4)
        ax.plot(df['frequency_n'], df['Va_n'], 'o-', label='A_n', markersize=4)
        ax.plot(df['frequency_n'], df['Vs_p'], 'o-', label='S_p', markersize=4)
        ax.plot(df['frequency_n'], df['Va_p'], 'o-', label='A_p', markersize=4)
        ax.set_title(f"S & A Components - $t_{{\\mathrm{{Co}}}} = {thickness[i]:.3f}$ nm", pad=15)
        ax.set_xlabel('$f$ (GHz)')
        ax.set_ylabel('Amplitude')
        ax.grid(True, which='both', ls='--', lw=0.5, alpha=0.7)
        ax.legend(loc='upper right', bbox_to_anchor=(1.0, 1.0), frameon=True, framealpha=0.8)

        # ξ_FMR
        ax = fig_xi.add_subplot(((len(paths) + 2) // 3), 3, i + 1)
        ax.plot(df['frequency_n'], df['xi_FMR_n']*1e2, 'o-', label='ξ_n', color='#4ea1d3', markersize=4)
        ax.plot(df['frequency_n'], df['xi_FMR_p']*1e2, 'o-', label='ξ_p', color='#e85a71', markersize=4)
        ax.plot(df['frequency_n'], df['xi_FMR']*1e2, '^-', label='ξ', color='#555555', markersize=4)
        
        # 平均値の水平線
        #if not np.isnan(df['xi_FMR_average'].iloc[0]):
        #    ax.axhline(y=df['xi_FMR_averageg'].iloc[0]*1e2, color='#454552', lw=2.5, linestyle='--',
        #              label=f'ξ_avg={df["xi_FMR_avg"].iloc[0]*1e2:.4f}')
        
        ax.set_title(f"ξ_FMR - $t_{{\\mathrm{{Co}}}} = {thickness[i]:.3f}$ nm", pad=15)
        ax.set_xlabel('$f$ (GHz)')
        ax.set_ylabel('$ξ_{FMR}\\,(×10^{-2})$')
        ax.grid(True, which='both', ls='--', lw=0.5, alpha=0.7)
        ax.legend(loc='upper right', bbox_to_anchor=(1.0, 1.0), frameon=True, framealpha=0.8)

    # 各figureの調整と表示
    for fig in [fig_signals, fig_kittel, fig_linewidth, fig_sa_ratio, fig_components, fig_xi]:
        fig.subplots_adjust(hspace=hspace, wspace=wspace)
        plt.show()

# グラフの表示を実行
plot_numbered_graphs(paths, thickness)
# %% [markdown]
# # AMR

# %%
R0_r=[]
for i, p in enumerate(paths):
    title = str(paths[i][titles:])
    try:
        t = (int(paths[i][start:].strip().replace('\r', '')))*slope+intercept + deltat
    except ValueError:
        print(f"Warning: Could not convert {paths[i][start:]} to integer, skipping...")
        continue
    print(title)

    R0 = []
    delta_R = []
    Ratio=[]
    Alpha = []
        
    foldername = str(paths[i])
    filename = glob.glob(foldername + '/data/AMR**')
    filename = filename[0]
    df = pd.read_csv(filename, header=8)
    
    angle = df['angle(deg)'][:]
    Resis = df['R(ohm)'][:]
    ###############################################################3
    def fitfunc(x, r0, delta_r, alpha, a):
        return r0 + delta_r * (np.cos(math.pi * (x / 180 + alpha / 180 )))** 2 + a * x
    para_ini = [300, 1, 0, 1]
    para_opt, cov = scipy.optimize.curve_fit(fitfunc, angle, Resis, para_ini)  # フィッティングパラメータの最適化
    R0_fit = para_opt[0]
    delta_R_fit = para_opt[1]
    Alpha_fit = para_opt[2]
    a = para_opt[3]
    
    ratio=delta_R_fit/R0_fit
    Ratio.append(-ratio)
    R0.append(R0_fit)
    R0_r.append(R0_fit)
    delta_R.append(-delta_R_fit)
    Alpha.append(Alpha_fit)

    R0about =float( '{0:.5}'.format(R0_fit))
    delta_Rabout = float ( '{0:.4}'.format(delta_R_fit))
    Alphaabout = float ( '{0:.5}'.format(Alpha_fit))
    Angle = np.arange(min(angle), max(angle))
    R = R0_fit + delta_R_fit * (np.cos(math.pi * (Angle/ 180 + Alpha_fit / 180 )))** 2 + a * Angle
    
#     fig = plt.figure(figsize=(8, 20))
#     plt.subplot(5,1,1)
    plt.plot(angle, Resis, marker="o", color="Gray", linestyle='None')
    plt.plot(Angle, R, color='Red', linewidth=2.0)
    plt.text(0, min(Resis),'R = '+ str(R0about) + '+' + str(delta_Rabout) + 'cos(θ+' + str(Alphaabout) + '°)^2')
    plt.xlabel('angle (°)')
    plt.ylabel('resistance (ohm)')
    plt.title('AMR')
    plt.tight_layout()
    plt.subplots_adjust(top=0.9)
    plt.show()
    
    ####データの保存##################################################################################################
    final_result = pd.DataFrame({
        "R0": R0,
        "delta_R": delta_R,
        "delta_R/R0":Ratio,
        "Alpha": Alpha
    })
    ResultForSaving = pd.DataFrame({
    })
    FinalResultForSaving = pd.concat([ResultForSaving, final_result], axis=1)
    plt.savefig(foldername + '/AMR_result.pdf')
    FinalResultForSaving.to_csv(foldername + '/AMR_result.csv' , index =None)
    
#for i, p in enumerate(paths):
#    title = str(paths[i][titles:])
#    print(f'{title},  thickness={thickness[i]}, R0={R0_r[i]}')
    

# %% [markdown]
# # JH

#%%

import math

A1 = []
A2 = []
angle = []

n = len(paths)
ncols = 2
nrows = math.ceil(n)
fig, axs = plt.subplots(nrows, ncols, figsize=(12, 4*n))

for i, p in enumerate(paths):
    title = str(paths[i][-2:])
    foldername = str(paths[i])
    try:
        t = (int(paths[i][start:].strip().replace('\r', '')))*slope+intercept + deltat
    except ValueError:
        print(f"Warning: Could not convert {paths[i][start:]} to integer, skipping...")
        continue
    print(title)
    filename = sorted(glob.glob(foldername+'/data' + '/**JH**'))

    fre_all = []
    current_all = []
    current = []

    for j, file in enumerate(filename):
        typ = re.search('(?<=JH)([^_]+)', file).group(1)
        delta_R = []

        if typ == 'DC':
            df = pd.read_table(file, header=8, sep=',')
            x2 = 1000 * df['I_dc(A)'] # mA
            y2 = df['R_dc(ohm)'] # ohm

            def fitfunc_dc(Current,a2,b, R02):
                return a2 * Current ** 2 + b * Current + R02

            para_ini_dc = [1, 1, 490]
            para_opt_dc, cov = scipy.optimize.curve_fit(fitfunc_dc, x2, y2, para_ini_dc)
            a2 = para_opt_dc[0]
            b = para_opt_dc[1]
            R02 = para_opt_dc[2]

            ax = axs[i, 1] if n > 1 else axs[1]
            ax.plot(x2, y2, marker=".", color="Gray", linestyle='None')
            Current = np.linspace(min(x2), max(x2),300)
            R2 = a2 * Current ** 2 + b * Current + R02
            ax.plot(Current, R2, color='Red', linewidth=2.0)
            ax.set_xlabel('current (mA)')
            ax.set_ylabel('resistance (ohm)')
            ax.set_title(title)
            A = a2

        elif typ == 'RF':
            df_RF = pd.read_table(file, header=11, sep=',')
            def fitfunc_mw(Power, a1, R0):
                return a1 * Power + R0

            for k in range(JH_Frenum):
                frequency = JH_Freini + k * JH_Frestep
                x1 = df_RF['Pmw(mW)'][df_RF['frequency_GHz(GHz)'].isin([frequency])]
                y1 = 1e-3*df_RF['R_rf(ohm)'][df_RF['frequency_GHz(GHz)'].isin([frequency])]

                para_ini_mw = [0.015, 2000]
                para_opt_mw, cov = scipy.optimize.curve_fit(fitfunc_mw, x1, 1000 * y1, para_ini_mw)
                a1 = para_opt_mw[0]
                R0 = para_opt_mw[1]

                Power = np.arange(min(x1), max(x1))
                R = a1 * Power + R0

                ax = axs[i, 0] if n > 1 else axs[0]
                ax.plot(x1, 1000*y1, marker="o", color=cm.cool(k/6), linestyle='None')
                ax.plot(Power, R, color=cm.cool(k/6), linewidth=2.0)
                ax.set_xlabel('microwave (mw)')
                ax.set_ylabel('resistance (ohm)')
                ax.set_title(title)
                A1.append(a1)
                delta_r = a1 * 100
                delta_R.append(delta_r)
                deltaR = np.array(delta_R)
                current = float(np.sqrt(2*delta_r/A))
                fre_all.append(frequency)
                current_all.append(current)
        else:
            pass

    resultForSaving = pd.DataFrame({
        "fre": fre_all,
        "I": current_all
    })
    FinalResultForSaving = pd.concat([resultForSaving])
    print('current=' + str(current_all))
    FinalResultForSaving.to_csv(foldername+ "/current.csv")
plt.tight_layout()
plt.show()
# %% [markdown]
# # xi_DL_E

# %%
# xi_DL_E

def safe_stdev(data):
    return stdev(data) if len(data) > 1 else 0  # データが1つの場合は0

print(thickness)
#thickness_used = []
inthickness = []
h_DL_all = []
xi_DL_E_all, xi_DL_E_err = [], []
xi_FMR_all, xi_FMR_err = [], []
Hres_n_all, Hres_p_all, Hres_all = [], [], []
alpha_n_all, alpha_p_all, alpha_all = [], [], []
Vs_n_all, Vs_p_all = [], []
Meff_n_all, Meff_p_all, Meff_all = [], [], []
w_n_all, w_p_all, w_all = [], [], []
inhomo_width_n_all, inhomo_width_p_all, inhomo_width_all = [], [], []
SW_n_all, SW_p_all = [], []
R0_all, delta_R_all, delta_R_R0_all = [], [], []
I_all, E_all = [], []

for i, p in enumerate(paths):
    title = str(paths[i][-2:])
    foldername = str(paths[i])
    try:
        t = (int(paths[i][start:].strip().replace('\r', '')))*slope+intercept + deltat
    except ValueError:
        print(f"Warning: Could not convert {paths[i][start:]} to integer, skipping...")
        continue

    print(title)
    filename = str(foldername + '/result.csv')
    

    Hres_n_i, Hres_p_i, Hres_i = [], [], []
    Vs_n_i, Vs_p_i = [], []
    alpha_n_i, alpha_p_i = [], []
    Meff_n_i, Meff_p_i = [], []
    w_n_i, w_p_i = [], []
    inhomo_width_n_i, inhomo_width_p_i = [], []
    SW_n_i, SW_p_i = [], []
    R0_i, delta_R_i, delta_R_R0_i = [], [], []
    I_i, E_i = [], []

    frequency = []
    A_sym_n, A_sym_p = [], []
    h_DL_n, h_DL_p, h_DL = [], [], []
    xi_DL_E_n, xi_DL_E_p, xi_DL_E = [], [], []
    xi_FMR = []

    #constant
    e = 1.602176634*10**(-19)
    gamma = 1.76085963023*10**(11)
    hbar = 1.054571817*10**(-34)
    mu0 = 1.26*10**(-6)
    theta = 135*np.pi/180
    
    print('thickness = '+ str(thickness[i]))
    if thickness[i] == 0:
        pass
    else:
        inthickness.append(thickness[i]**(-1))

    df = pd.read_csv(str(filename))
    df_AMR = pd.read_csv(str(foldername+'/AMR_result.csv'))
    df_JH = pd.read_csv(str(foldername+'/current.csv'))    

    
    #  xi_DL^E on each frequency  #
    for j in range (JH_Frenum):
        JH_Fre = JH_Freini + j * JH_Frestep
        R0 = df_AMR['R0'].iloc[0]
        delta_R = abs(float(df_AMR['delta_R'].iloc[0]))
        delta_R_R0 = delta_R/R0 
        I   = float(df_JH.loc[df_JH['fre']==JH_Fre, 'I'].iloc[0] *10**(-3))
        E = I * R0/(l*10**(-6))

        #f = (df.loc[df['frequency_n']==JH_Fre, 'frequency_n'].iloc[0]) *10**9
        #Hres_n = float(df.loc[df['frequency_n']==JH_Fre, 'Hres_n'].iloc[0] *10**(-3))
        #Hres_p = float(df.loc[df['frequency_n']==JH_Fre, 'Hres_p'].iloc[0] *10**(-3))
        #Hres = (Hres_p+(-Hres_n))/2
        #alpha_n = float(df.loc[df['frequency_n']==JH_Fre, 'alpha_n'].iloc[0])
        #alpha_p = float(df.loc[df['frequency_n']==JH_Fre, 'alpha_p'].iloc[0])
        #Vs_n = float(df.loc[df['frequency_n']==JH_Fre, 'Vs_n'].iloc[0])
        #Vs_p = float(df.loc[df['frequency_n']==JH_Fre, 'Vs_p'].iloc[0])
        #Meff_n = float(df.loc[df['frequency_n']==JH_Fre, 'Ms_n'].iloc[0])
        #Meff_p = float(df.loc[df['frequency_n']==JH_Fre, 'Ms_p'].iloc[0])
        #w_n = float(df.loc[df['frequency_n']==JH_Fre, 'w_n'].iloc[0] *10**(-3))
        #w_p = float(df.loc[df['frequency_n']==JH_Fre, 'w_p'].iloc[0] *10**(-3))
        #inhomo_width_n = float(df.loc[df['frequency_n']==JH_Fre, 'inhomoH_n'].iloc[0] *10**(-3))
        #inhomo_width_p = float(df.loc[df['frequency_n']==JH_Fre, 'inhomoH_p'].iloc[0] *10**(-3))
        #xi_FMR_j = float(df.loc[df['frequency_n']==JH_Fre, 'xi_FMR'].iloc[0])
        f = float(df['frequency_n'][df['frequency_n'].isin([JH_Fre])] *10**9)
        Hres_n = float(df['Hres_n'][df['frequency_n'].isin([JH_Fre])] *10**(-3))
        Hres_p = float(df['Hres_p'][df['frequency_n'].isin([JH_Fre])] *10**(-3))
        Hres = (Hres_p+(-Hres_n))/2
        alpha_n = float(df['alpha_n'][df['frequency_n'].isin([JH_Fre])])
        alpha_p = float(df['alpha_p'][df['frequency_n'].isin([JH_Fre])])
        Vs_n = float(df['Vs_n'][df['frequency_n'].isin([JH_Fre])])
        Vs_p = float(df['Vs_p'][df['frequency_n'].isin([JH_Fre])])
        Meff_n = float(df['Ms_n'][df['frequency_n'].isin([JH_Fre])])
        Meff_p = float(df['Ms_p'][df['frequency_n'].isin([JH_Fre])])
        w_n = float(df['w_n'][df['frequency_n'].isin([JH_Fre])] *10**(-3))
        w_p = float(df['w_p'][df['frequency_n'].isin([JH_Fre])] *10**(-3))
        inhomo_width_n = float(df['inhomo_width_n'][df['frequency_n'].isin([JH_Fre])] *10**(-3))
        inhomo_width_p = float(df['inhomo_width_p'][df['frequency_n'].isin([JH_Fre])] *10**(-3))
        xi_FMR_j = float(df['xi_FMR'][df['frequency_n'].isin([JH_Fre])])
       
        ##############
       
        frequency.append(f)        
        Hres_n_i.append(-Hres_n)
        Hres_p_i.append(Hres_p)
        Hres_i.append(Hres)
        Vs_n_i.append(Vs_n)
        Vs_p_i.append(-Vs_p)
        alpha_n_i.append(alpha_n)
        alpha_p_i.append(alpha_p)
        Meff_n_i.append(-Meff_n)
        Meff_p_i.append(Meff_p)
        w_n_i.append(w_n)
        w_p_i.append(w_p)
        inhomo_width_n_i.append(inhomo_width_n)
        inhomo_width_p_i.append(inhomo_width_p)
        SW_n_i.append(abs(Vs_n*w_n))
        SW_p_i.append(abs(Vs_p*w_p))
        R0_i.append(R0)
        delta_R_i.append(delta_R)
        delta_R_R0_i.append(delta_R_R0)            
        I_i.append(I)
        E_i.append(E)
        ##############

        A_sym_n_j = float(gamma*(Hres_n+Meff_n)*Hres_n/(2*np.pi*f*w_n*(2*Hres_n+Meff_n)))
        A_sym_p_j = float(gamma*(Hres_p+Meff_p)*Hres_p/(2*np.pi*f*w_p*(2*Hres_p+Meff_p)))
        A_sym_n.append(A_sym_n_j)
        A_sym_p.append(A_sym_p_j)

        h_DL_n_j = float(2*Vs_n/(A_sym_n_j*I*delta_R*np.cos(theta)*np.sin(2*theta)))
        h_DL_p_j = float(2*Vs_p/(A_sym_p_j*I*delta_R*np.cos(theta)*np.sin(2*theta)))
        h_DL_j = (h_DL_n_j + h_DL_p_j)/2
        h_DL.append(abs(h_DL_j))
    
        #xi_DL_E_n_j = float((2*e/hbar)/mu0*(-Meff_n)*t_FM*10**(-9)*(h_DL_n_j/E))
        #xi_DL_E_p_j = float((2*e/hbar)/mu0*(-Meff_p)*t_FM*10**(-9)*(h_DL_p_j/E))
        #xi_DL_E_j = (xi_DL_E_p_j - xi_DL_E_n_j)*0.5*10**(-5)
        xi_DL_E_n_j = float((2*e/hbar)/mu0*(-Ms)*t_FM*10**(-9)*(h_DL_n_j/E))
        xi_DL_E_p_j = float((2*e/hbar)/mu0*Ms*t_FM*10**(-9)*(h_DL_p_j/E))
        xi_DL_E_j = (xi_DL_E_p_j - xi_DL_E_n_j)*0.5*10**(-5)


        xi_DL_E_n.append(xi_DL_E_n_j)
        xi_DL_E_p.append(xi_DL_E_p_j)
        xi_DL_E.append(-xi_DL_E_j)

        xi_FMR.append(xi_FMR_j)

    print('thickness = ' + str(thickness[i]), 'xi_DL^E = '+str(mean(xi_DL_E)) )
    ## エラーバー用
    xi_DL_E_mean = mean(xi_DL_E)
    xi_DL_E_stdev = safe_stdev(xi_DL_E)
    xi_DL_E_all.append(xi_DL_E_mean)
    xi_DL_E_err.append(xi_DL_E_stdev)
    xi_FMR_all.append(mean(xi_FMR))
    xi_FMR_err.append(safe_stdev(xi_FMR))
    h_DL_mean = mean(h_DL)
    h_DL_all.append(h_DL_mean)

    Hres_n_all.append(mean(Hres_n_i))    
    Hres_p_all.append(mean(Hres_p_i))
    Hres_all.append(mean(Hres_i))    
    Vs_n_all.append(mean(Vs_n_i))    
    Vs_p_all.append(mean(Vs_p_i))
    alpha_n_all.append(mean(alpha_n_i))    
    alpha_p_all.append(mean(alpha_p_i))
    alpha_all.append((mean(alpha_n_i) + mean(alpha_p_i))/2)
    Meff_n_all.append(mean(Meff_n_i))
    Meff_p_all.append(mean(Meff_p_i))
    Meff_all.append((mean(Meff_n_i) + mean(Meff_p_i))/2)
    w_n_all.append(mean(w_n_i))
    w_p_all.append(mean(w_p_i))
    w_all.append((mean(w_n_i) + mean(w_p_i))/2)
    inhomo_width_n_all.append(mean(inhomo_width_n_i))
    inhomo_width_p_all.append(mean(inhomo_width_p_i))
    inhomo_width_all.append((mean(inhomo_width_n_i) + mean(inhomo_width_p_i))/2)
    SW_n_all.append(SW_n_i)
    SW_p_all.append(SW_p_i)
    R0_all.append(mean(R0_i))
    delta_R_all.append(mean(delta_R_i))
    delta_R_R0_all.append(mean(delta_R_R0_i))
    I_all.append(mean(I_i))
    E_all.append(mean(E_i))
    
    #if len(xi_DL_E):      # 計算が成功した場合だけ
    #    thickness_used.append(thickness[i])
    #    xi_DL_E_all.append(mean(xi_DL_E))

    final_result = pd.DataFrame({
    "frequency": frequency,
    "xi_DL^E" : xi_DL_E,
    })

    ResultForSaving = pd.DataFrame({
    })
    ResultForSaving_r = ResultForSaving.reset_index()
    FinalResultForSaving = pd.concat([ResultForSaving_r, final_result], axis=1)
    FinalResultForSaving.to_csv(foldername+"/xi_DL^E.csv" )

#######################
Final_result = pd.DataFrame({
    "thickness": thickness,
    "xi_DL^E": xi_DL_E_all
})


ResultForSavingall = pd.DataFrame({
})
ResultForSavingall_r = ResultForSavingall.reset_index()
FinalResultForSavingall = pd.concat([ResultForSavingall_r, Final_result], axis=1)
FinalResultForSavingall.to_csv(top_level_dir_path+"/xi_DL^E.csv" )

fig = plt.figure(figsize = (6,4))
# t_Pt vs xi_DL_E
# plt.errorbar(thickness, xi_DL_E_all, yerr = xi_DL_E_err, fmt = "o", markersize = 10, capsize=4,ecolor="black", markeredgecolor="black", color="None") 
plt.plot(thickness, xi_DL_E_all, marker = "o", markersize = 12, markeredgecolor="black", color="gray", lw=0) 
plt.xlim(0,)
# if FM == 'Py':
#     plt.ylim(0,4)
# if FM == 'Ni':
#     plt.ylim(0,6)
plt.ylim(0,0.5)
plt.gca().xaxis.set_minor_locator(plt.MultipleLocator(2.5))
plt.gca().yaxis.set_minor_locator(plt.MultipleLocator(0.1))
plt.xlabel(x_name)
plt.ylabel('$ξ_{DL}^E$ ($10^{5}Ω^{-1}$m$^{-1}$)')
plt.show()

# t_Pt vs xi_FMR
plt.errorbar(thickness,xi_FMR_all, yerr=xi_FMR_err, fmt='o', markersize=8) 
plt.xlabel(x_name)
plt.ylabel('$ξ_{FMR}$')
########################
plt.savefig(top_level_dir_path + '/xi_DL_E.eps')










# %%
