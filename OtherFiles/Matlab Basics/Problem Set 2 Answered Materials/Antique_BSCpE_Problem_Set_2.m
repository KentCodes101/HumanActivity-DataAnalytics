%% a) Impulse Function Response
% Displaying the answered equation first
disp('Equation: c(t) = (1/2)e^(-t) - (1/2)e^(-3t)');

% Define time vector to capture the transient response clearly
t = 0:0.01:8; 

% Calculate the response based on the derived equation
c_impulse = (1/2)*exp(-t) - (1/2)*exp(-3*t);

% Plot the results
figure;
plot(t, c_impulse, 'LineWidth', 1.5);
title('System Response to Impulse Input \delta(t)');
xlabel('Time t (seconds)');
ylabel('Amplitude c(t)');
grid on;

%% b) Unit-Step Function Response
% Displaying the answered equation first
disp('Equation: c(t) = 1/3 - (1/2)e^(-t) + (1/6)e^(-3t)');

% Define time vector
t = 0:0.01:8; 

% Calculate the response based on the derived equation
c_step = (1/3) - (1/2)*exp(-t) + (1/6)*exp(-3*t);

% Plot the results
figure;
plot(t, c_step, 'LineWidth', 1.5);
title('System Response to Unit-Step Input u(t)');
xlabel('Time t (seconds)');
ylabel('Amplitude c(t)');
grid on;

%% c) Ramp Function Response
% Displaying the answered equation first
disp('Equation: c(t) = (1/3)t - 4/9 + (1/2)e^(-t) - (1/18)e^(-3t)');

% Define time vector
t = 0:0.01:8; 

% Calculate the response based on the derived equation
c_ramp = (1/3)*t - (4/9) + (1/2)*exp(-t) - (1/18)*exp(-3*t);

% Plot the results
figure;
plot(t, c_ramp, 'LineWidth', 1.5);
title('System Response to Ramp Input tu(t)');
xlabel('Time t (seconds)');
ylabel('Amplitude c(t)');
grid on;