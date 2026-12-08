import numpy as np
import matplotlib.pyplot as plt
import pywt

# ------------------------------------------------------------------
# Часовий ряд D (кількість публікацій за добу).
# У методичці наведено лише початок і кінець ряду (середина пропущена "..."),
# тому середину ряду згенеровано відтворювано (seed = 3, варіант 3):
# пуассонівський потік із середнім ~30 і повільною хвилею, кілька сплесків.
# ------------------------------------------------------------------
head = [1, 2, 0, 1, 2, 0, 0, 0, 0, 1, 3, 0, 11, 35, 40, 22, 43, 52, 35, 32]
tail = [38, 45, 23, 43, 23, 53, 10, 19, 55, 38, 37, 44, 16, 22, 5, 12, 32, 35, 40]
rng = np.random.default_rng(3)
n_mid = 590 - len(head) - len(tail)
k = np.arange(n_mid)
lam = 30 + 6 * np.sin(2 * np.pi * k / 180)          # повільна хвиля (тренд)
lam[[180, 360, 520]] += 55                          # поодинокі сплески
mid = rng.poisson(lam).tolist()
D = head + mid + tail
N = len(D)
np.savetxt('series_D.txt', np.array(D, dtype=int), fmt='%d')
print('N =', N, ' mean =', round(np.mean(D), 2), ' std =', round(np.std(D), 2),
      ' min =', min(D), ' max =', max(D))

plt.rcParams['figure.figsize'] = (9, 7)

# ------------------------- 1. Віконне згладжування -------------------------
# s_t = 1/w * sum_{k=-[w/2]}^{[w/2]} d_{t+k},  w = 2j+1,  j = 0..M-1
M = 8
Z = np.zeros((M, N))
for j in range(M):
    for k in range(N):
        if j <= k < N - j:
            # виправлено помилки коду методички: цикл l має йти до j включно,
            # а центральний елемент D[k] додається (а не віднімається)
            s = D[k]
            for l in range(1, j + 1):
                s += D[k - l] + D[k + l]
            Z[j][k] = s / (2 * j + 1)
        else:
            Z[j][k] = D[k]          # на краях ряду вікно не вміщується

C = Z[7].copy()                     # у методичці C = D - це не копія, а посилання на D
fig, (ax0, ax1, ax2) = plt.subplots(3, 1)
ax0.plot(D)
ax0.set_title('Рівні згладжування часового ряду')
ax1.plot(C)
ax1.set_title('Віконне згладжування, w = 15 (j = 7)')
ax2.pcolor(Z, cmap='plasma')
ax2.set_title('Згладжування (вісь ординат - j, ширина вікна w = 2j+1)')
fig.tight_layout()
plt.savefig('fig_window.png', dpi=110)
plt.show()
print('Window smoothing: std of rows j=0..7 :', np.round(Z[:, 10:N - 10].std(axis=1), 2))

# ---------------------- 2. Експоненціальне згладжування ---------------------
# s_0 = d_0,  s_t = alpha * d_t + (1 - alpha) * s_{t-1},  alpha = j / M
M = 5
Z = np.zeros((M, N))
for j in range(M):
    alf = j / M
    Z[j][0] = D[0]
    for k in range(1, N):
        Z[j][k] = D[k] * alf + Z[j][k - 1] * (1 - alf)

C = Z[2].copy()
fig, (ax0, ax1, ax2) = plt.subplots(3, 1)
ax0.plot(D)
ax0.set_title('Рівні експоненційного згладжування')
ax1.plot(C)
ax1.set_title('Експоненційне згладжування, alpha = 0.4')
ax2.pcolor(Z, cmap='plasma')
ax2.set_title('Згладжування (вісь ординат - j, alpha = j/5)')
fig.tight_layout()
plt.savefig('fig_exp.png', dpi=110)
plt.show()
print('Exp smoothing: std of rows alpha=0,0.2,..,0.8 :', np.round(Z[:, 10:].std(axis=1), 2))


# ------------------------- 3. Вейвлет-скейлограма ---------------------------
def scaleogram(x, wavelet, title, filename):
    f_s = 100                           # Sampling rate
    t = range(len(x))
    fig, (ax1, ax4) = plt.subplots(2, 1, sharex=True, figsize=(10, 8))
    ax1.plot(t, x)
    ax1.grid(True)
    ax1.set_ylabel("Кількість публікацій")
    ax1.set_title("Динаміка публікацій")
    cwtmatr, freqs = pywt.cwt(x, range(1, len(x)), wavelet, sampling_period=1 / f_s)
    ax4.pcolormesh(t, freqs, cwtmatr, vmin=-100, cmap="inferno", shading='auto')
    ax4.set_ylim(0, 10)
    ax4.set_ylabel("Масштаб (частота, Гц)")
    ax4.set_xlabel("Час")
    ax4.set_title(title)
    plt.savefig(filename, dpi=100)
    plt.show()
    return cwtmatr


x = np.array(D, dtype=float)
c_mexh = scaleogram(x, "mexh", "Скейлограма на базі вейвлету MexH", 'fig_cwt_mexh.png')
c_morl = scaleogram(x, "morl", "Скейлограма на базі вейвлету Морле (morl)", 'fig_cwt_morl.png')
c_gaus = scaleogram(x, "gaus1", "Скейлограма на базі вейвлету WAVE (gaus1)", 'fig_cwt_gaus1.png')

for name, c in (('mexh', c_mexh), ('morl', c_morl), ('gaus1', c_gaus)):
    small = np.abs(c[:20]).mean()          # дрібні масштаби (1..20)
    large = np.abs(c[100:300]).mean()      # великі масштаби (100..300)
    print('%-6s |W| mean: scales 1-20 = %8.2f ; scales 100-300 = %8.2f ; max |W| = %8.2f' %
          (name, small, large, np.abs(c).max()))
