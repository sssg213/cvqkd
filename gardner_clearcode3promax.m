function [y,result] = gardner_clearcode3promax(sig,opt)
%%%%%%%%%
% 输入输出逻辑更新
% 修改方向：不应该是offset动，而是多算一路和少算一路的问题
% 
%%%%%%%%%
%% 输入
% 符号数：N
% 采样数：K
% Npar：并行路数
% StartIdx：有效符号开始位置
% sampleStream：信号
y = sig;

regBit = opt.regBit;
Npar = opt.Npar;
filterType = opt.filterType;
Kp = opt.Kp; %g1: 5.41e-2 收敛速度，越大越猛
Ki = opt.Ki; %g2: 3.82e-6
sampleStream = sig.samples{1};
% Ns = length(sampleStream);
N = sig.physical.samplerate/sig.logical{1}.symbolrate;
regValue = 2^(regBit-2); % 缩放值
regValueHigh = regValue^2;


%%  retiming
% 输入信号标准幅度 regValue
% e/w/k标准幅度 regValueHigh
xI = round(regValue*real(sampleStream));  % round用来模拟寄存器有效位数的截断
xQ = round(regValue*imag(sampleStream));

numSym = floor(length(sampleStream)/N);
uAll = 0*ones(1,floor(numSym/Npar*N)); % 拉格朗日的u

% offset = Npar-1; % offset极限取值 1 to 2*Npar-3
yI = zeros(N*numSym,1);
yQ = zeros(N*numSym,1);
eI = zeros(numSym,1);
eQ = zeros(numSym,1);
% wI = zeros(numSym,1);
% wQ = zeros(numSym,1);
yitaAll = zeros(floor(numSym/Npar*N)+opt.calDelay+1,1);

% LIreg =0;   LQreg =0;
kIreg =0;   kQreg =0;
% eIregClk =zeros(Npar,1); eQregClk =zeros(Npar,1);
eIreg =zeros(Npar-1,1); eQreg =zeros(Npar-1,1);
% wIreg =0;   wQreg =0;
ureg = opt.uStart*regValueHigh;
ZI = zeros(1+Npar,1);
% regInter_I = zeros(1+Npar,1);
ZQ = zeros(1+Npar,1);
% regInter_Q = zeros(1+Npar,1);

% 初始化
regWithClk_I = xI(1:Npar+4); % [LastClk ThisClk NextClk]
regWithClk_Q = xQ(1:Npar+4); % [LastClk ThisClk NextClk]

outIdx = 1;
uFlag1 = false; % uFlag1 控制Z1是否输出
uFlag2 = true;  % uFlag2 控制Z2是否输出
clkMarker = [];
flagEvenOdd = true;
for Clk = 1:N*numSym/Npar

    %%% 输入信号预处理，Npar+4个数据，前4个是上个帧的最后四个
    regWithClk_I(1:4) = regWithClk_I(Npar+1:Npar+4);
    regWithClk_Q(1:4) = regWithClk_Q(Npar+1:Npar+4);
    regWithClk_I(5:Npar+4) = xI(1+(Clk-1)*Npar:Clk*Npar);
    regWithClk_Q(5:Npar+4) = xQ(1+(Clk-1)*Npar:Clk*Npar);

    %%% u更新, u每个符号1个
    ureg = round(ureg - yitaAll(Clk)) ; % round用来模拟寄存器有效位数的截断
    if(ureg<0)
        clkMarker = [clkMarker;Clk];
        flagEvenOdd = ~flagEvenOdd;
        ureg = ureg+regValueHigh;
        if strcmpi(filterType,'lag')
            uFlag2 = false;
        elseif strcmpi(filterType,'pwx')
            uFlag1 = true;
        end
    elseif(ureg>regValueHigh)
        clkMarker = [clkMarker;Clk];
        flagEvenOdd = ~flagEvenOdd;
        ureg = ureg-regValueHigh;
        if strcmpi(filterType,'lag')
            uFlag1 = true;
        elseif strcmpi(filterType,'pwx')
            uFlag2 = false;
        end
        %这里加减要根据下面插值滤波器判断
    else
        uFlag1 = false;
        uFlag2 = true;
    end

    if strcmpi(filterType,'lag')
        %%%% 拉格朗日
        for it = 1:1+Npar
            %%%%% round用来模拟寄存器有效位数的截断
            %%%%% ZI(1):上个clk的最后一个结果；ZI(2:end)对应一次clk的四个输出，按时间顺序排列
%             ZI(it) = round(interpolatorLag(xI(samp1-2+it:samp1+1+it),ureg/regValueHigh)); % Inphase
%             ZQ(it) = round(interpolatorLag(xQ(samp1-2+it:samp1+1+it),ureg/regValueHigh)); % Quadrature
            ZI(it) = round(interpolatorLag(regWithClk_I(it:it+3),ureg/regValueHigh)); % Inphase
            ZQ(it) = round(interpolatorLag(regWithClk_Q(it:it+3),ureg/regValueHigh)); % Quadrature
        end
    elseif strcmpi(filterType,'pwx')
        %%%% 分段抛物线
        %%%%% H(Z) = 0.5*u^2*(Z0-Z1-Z2+Z3)+0.5*u*(-Z0+Z1-Z2-Z3)+u*Z1+Z2
        for it = 1:1+Npar
%             ZI(it) = round(interpolatorPwx(xI(samp1-2+it:samp1+1+it),ureg/regValueHigh)); % Inphase
%             ZQ(it) = round(interpolatorPwx(xQ(samp1-2+it:samp1+1+it),ureg/regValueHigh)); % Quadrature
            ZI(it) = round(interpolatorPwx(regWithClk_I(it:it+3),ureg/regValueHigh)); % Inphase
            ZQ(it) = round(interpolatorPwx(regWithClk_Q(it:it+3),ureg/regValueHigh)); % Quadrature
        end
    end
    % 
% 
    %%%% 输出y赋值，实际电路可能需要
    % uFlag1 控制Z1是否输出
    % uFlag2 控制Z2是否输出
    yI(outIdx:outIdx+Npar-2+uFlag1+uFlag2)=ZI(3-uFlag1-uFlag2:1+Npar);
    yQ(outIdx:outIdx+Npar-2+uFlag1+uFlag2)=ZQ(3-uFlag1-uFlag2:1+Npar);
    outIdx = outIdx+Npar-1+uFlag1+uFlag2;

    %%%% ureg赋值到uAll用于后续画图，本身没用
    uAll(Clk) = ureg/regValueHigh;
%   
    
    %%% Gardner:定时误差计算 + 环路滤波器
%     for it = 1:Npar/N
%         %%%% Inphase
%         %%%%% err = (ZI3-ZI1) * ZI2
%         eIreg(it) = (ZI(3+(it-1)*N) - ZI(1+(it-1)*N)) * ZI(2+(it-1)*N);
%         kIreg(it) = kIreg(it) + Ki*eIreg(it);
%         LIreg(it) = Kp*eIreg(it);
%         wIreg(it) = LIreg(it) + kIreg(it);       % error */
%         eI(Npar/2*(Clk-1)+it) = eIreg(it)/regValueHigh;
%         wI(Npar/2*(Clk-1)+it) = wIreg(it)/regValueHigh;
%         %%%% Quadrature
%         eQreg(it) = (ZQ(3+(it-1)*N) - ZQ(1+(it-1)*N)) * ZQ(2+(it-1)*N);   
%         kQreg(it) = kQreg(it) + Ki*eQreg(it);
%         LQreg(it) = Kp*eQreg(it);
%         wQreg(it) = LQreg(it) + kQreg(it);       % error */
%         eQ(Npar/2*(Clk-1)+it) = eQreg(it)/regValueHigh;
%         wQ(Npar/2*(Clk-1)+it) = wQreg(it)/regValueHigh;
%         %%% NCO控制, yita每个符号一个
%     end
%     for it = 1:Npar
%         %%%% Inphase
%         %%%%% err = (ZI3-ZI1) * ZI2
% %         if flagEvenOdd
%             eIregClk(it) = (ZI(3+(it-1)*N) - ZI(1+(it-1)*N)) * ZI(2+(it-1)*N);
%             eQregClk(it) = (ZQ(3+(it-1)*N) - ZQ(1+(it-1)*N)) * ZQ(2+(it-1)*N);   
% %         else
% %             eIreg(it) = (ZI(4+(it-1)*N) - ZI(2+(it-1)*N)) * ZI(3+(it-1)*N);
% %             eQreg(it) = (ZQ(4+(it-1)*N) - ZQ(2+(it-1)*N)) * ZQ(3+(it-1)*N);   
% %         end
%         %%%% Quadrature
%         %%% NCO控制, yita每个符号一个
%     end
    eIreg = (ZI(3:Npar+1)-ZI(1:Npar-1)).*ZI(2:Npar);
    eQreg = (ZQ(3:Npar+1)-ZQ(1:Npar-1)).*ZQ(2:Npar);
    if flagEvenOdd
        meanEI = mean(eIreg(1:2:end));
        meanEQ = mean(eQreg(1:2:end));
        eI(Npar/N*(Clk-1)+1:Npar/N*Clk) = eIreg(1:2:Npar-1)/regValueHigh;
        eQ(Npar/N*(Clk-1)+1:Npar/N*Clk) = eQreg(1:2:Npar-1)/regValueHigh;
    else
        meanEI = mean(eIreg(2:2:end));
        meanEQ = mean(eQreg(2:2:end));
        eI(Npar/N*(Clk-1)+1:Npar/N*Clk-1) = eIreg(2:2:Npar-2)/regValueHigh;
        eQ(Npar/N*(Clk-1)+1:Npar/N*Clk-1) = eQreg(2:2:Npar-2)/regValueHigh;
    end
    
    kIreg = kIreg + Ki*meanEI;
    LIreg = Kp*meanEI;
    wIreg = LIreg + kIreg;       % error */
    kQreg = kQreg + Ki*meanEQ;
    LQreg = Kp*meanEQ;
    wQreg = LQreg + kQreg;       % error */

    yitaAll(Clk+1+opt.calDelay) = ((wIreg+wQreg)/2);    
%     yitaAll(Clk) = yita;

end

%% 输出配置
% 监测EVM
outSamples = complex(yI,yQ);
outSamplesOdd = outSamples(1:2:end);
outSamplesEven = outSamples(2:2:end);
sigPowerOdd = sqrt(mean(outSamplesOdd.*conj(outSamplesOdd)));
outSamplesOdd = outSamplesOdd/(sigPowerOdd);
sigPowerEven = sqrt(mean(outSamplesEven.*conj(outSamplesEven)));
outSamplesEven = outSamplesEven/(sigPowerEven);

outSamplesOddMag = abs(outSamplesOdd);
outSamplesEvenMag = abs(outSamplesEven);
EMMOdd = mean(abs(outSamplesOddMag-1));
EMMEven = mean(abs(outSamplesEvenMag-1));

if EMMOdd>EMMEven % 幅度优化
    y.samples{1} = outSamples/sigPowerEven*sqrt(2);
else
    y.samples{1} = outSamples/sigPowerOdd*sqrt(2);
end

result.uAll = uAll;
result.eI = eI;
result.eQ = eQ;
result.wI = yitaAll/regValueHigh;
result.clkMarker = clkMarker;