# importa a biblioteca numpy para manipulação eficiente de matrizes
import numpy as np

# importa heapq para usar fila de prioridade (min-heap) no Dijkstra
import heapq

# importa pygame para visualização gráfica
import pygame

# importa sys para permitir encerramento do programa
import sys


# função principal do algoritmo de Dijkstra
def dijkstra(grid, start, goal):
    # obtém altura (h), largura (w) e número de canais (c) da matriz
    h, w, c = grid.shape

    # garante que existem exatamente 2 canais (caminho + resultado)
    assert c == 2

    # extrai o canal 0 (caminhável) e converte para booleano (True/False)
    walkable = grid[:, :, 0].astype(bool)

    # cria matriz de distâncias inicializada com infinito
    dist = np.full((h, w), np.inf, dtype=np.float64)

    # cria matriz para armazenar predecessores (caminho)
    prev = np.full((h, w, 2), -1, dtype=np.int32)

    # define distância inicial como 0
    dist[start] = 0.0

    # cria heap com tupla (distância, x, y)
    heap = [(0.0, start[0], start[1])]

    # define movimentos possíveis (4 direções)
    neighbors = [(1, 0), (-1, 0), (0, 1), (0, -1)]

    # flag para indicar se encontrou caminho
    found = False

    # loop principal enquanto houver nós na fila
    while heap:
        # remove o nó com menor distância
        d, x, y = heapq.heappop(heap)

        # ignora se já existe um caminho melhor
        if d > dist[x, y]:
            continue

        # verifica se chegou ao destino
        if (x, y) == goal:
            found = True
            break

        # percorre vizinhos
        for dx, dy in neighbors:
            # calcula posição do vizinho
            nx, ny = x + dx, y + dy

            # verifica se está dentro do grid e é caminhável
            if 0 <= nx < h and 0 <= ny < w and walkable[nx, ny]:
                # custo uniforme (1 por passo)
                nd = d + 1.0

                # relaxamento: encontrou caminho melhor
                if nd < dist[nx, ny]:
                    dist[nx, ny] = nd  # atualiza distância
                    prev[nx, ny] = [x, y]  # salva predecessor
                    heapq.heappush(heap, (nd, nx, ny))  # adiciona ao heap

    # limpa o canal de caminho anterior
    grid[:, :, 1] = 0

    # se não encontrou caminho, encerra
    if not found:
        return False

    # começa reconstrução do caminho a partir do destino
    cx, cy = goal

    while True:
        # marca célula como parte do caminho
        grid[cx, cy, 1] = 1

        # obtém predecessor
        px, py = prev[cx, cy]

        # se não há predecessor, chegou no início
        if px == -1 and py == -1:
            break

        # anda para o predecessor
        cx, cy = px, py

    return True


# gera matriz de teste
def gerar_matriz_teste(h=50, w=50):
    # cria grid com 2 canais (caminhável + caminho)
    grid = np.zeros((h, w, 2), dtype=np.uint8)

    # define tudo como caminhável inicialmente
    grid[:, :, 0] = 1

    # fixa seed para reproducibilidade
    np.random.seed(0)

    # gera obstáculos aleatórios (20%)
    obstaculos = np.random.rand(h, w) < 0.2

    # aplica obstáculos
    grid[obstaculos, 0] = 0

    # garante corredor vertical na coluna 0
    grid[:, 0, 0] = 1

    # garante corredor horizontal na última linha
    grid[h-1, :, 0] = 1

    return grid


# desenha uma matriz na tela
def desenhar_matriz(surface, matriz, offset_x, cell_size):
    # obtém dimensões
    h, w = matriz.shape

    # percorre cada célula
    for i in range(h):
        for j in range(w):
            # define cor: branco (1) ou preto (0)
            cor = (255, 255, 255) if matriz[i, j] == 1 else (0, 0, 0)

            # desenha retângulo correspondente
            pygame.draw.rect(
                surface,
                cor,
                (offset_x + j * cell_size, i * cell_size, cell_size, cell_size)
            )


# função principal
def main():
    # gera grid de teste
    grid = gerar_matriz_teste()

    # define ponto inicial
    start = (0, 0)

    # define ponto final inicial
    goal = (0, 0)

    # executa dijkstra inicial
    dijkstra(grid, start, goal)

    # inicializa pygame
    pygame.init()

    # tamanho de cada célula em pixels
    cell_size = 5

    # obtém dimensões do grid
    h, w = grid.shape[:2]

    # largura total (duas matrizes lado a lado)
    largura = w * cell_size * 2

    # altura total
    altura = h * cell_size

    # cria janela
    screen = pygame.display.set_mode((largura, altura))

    # título da janela
    pygame.display.set_caption("Dijkstra Interativo")

    # controle de FPS
    clock = pygame.time.Clock()

    # loop principal
    while True:
        # processa eventos
        for event in pygame.event.get():
            # fechamento da janela
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

            # clique do mouse
            if event.type == pygame.MOUSEBUTTONDOWN:
                # obtém posição do clique
                mx, my = pygame.mouse.get_pos()

                # verifica se clicou no mapa da esquerda
                if mx < w * cell_size:
                    # converte pixel para coordenada de grid
                    gx = my // cell_size
                    gy = mx // cell_size

                    # valida limites
                    if 0 <= gx < h and 0 <= gy < w:
                        # verifica se é célula caminhável
                        if grid[gx, gy, 0] == 1:
                            # atualiza origem como último destino
                            start = goal

                            # novo destino
                            goal = (gx, gy)

                            # recalcula caminho
                            dijkstra(grid, start, goal)

        # limpa tela com cinza escuro
        screen.fill((50, 50, 50))

        # extrai canal caminhável
        walkable = grid[:, :, 0]

        # extrai canal de caminho
        path = grid[:, :, 1]

        # desenha mapa (esquerda)
        desenhar_matriz(screen, walkable, 0, cell_size)

        # desenha caminho (direita)
        desenhar_matriz(screen, path, w * cell_size, cell_size)

        # atualiza tela
        pygame.display.flip()

        # limita FPS a 60
        clock.tick(60)


# ponto de entrada do programa
if __name__ == "__main__":
    main()