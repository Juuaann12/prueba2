import numpy as np
import matplotlib.pyplot as plt
import cv2
from fontTools.misc.cython import returns


class Timagenes():
    def __init__ (self):
        self.imagenColor=None
        self.imagenGris=None
        self.imagenautocon=None
    def cargarImagen(self,ruta):
        self.imagenColor=cv2.imread(ruta)
        return self.imagenColor
    def histogramaImagen(self):
        h = np.zeros(256)
        a = self.imagenColor.shape
        x = a[0]
        y = a[1]
        for i in range(x):
            for j in range(y):
                p = self.imagenColor[i,j][0]
                h[p]+=1
        return h
    def calcularImagenGris(self):
        self.imagenGris = np.copy(self.imagenColor)

        a = self.imagenColor.shape
        x = a[0]
        y = a[1]
        for i in range(x):
            for j in range(y):
                b, g, r = self.imagenColor[i, j]
                gris = int(0.114 * b + 0.587 * g + 0.299 * r)
                self.imagenGris[i, j] = [gris, gris, gris]
        return self.imagenGris

    def histogramaNormalizado(self):
        h = self.histogramaImagen()
        tolpixel = np.sum(h)
        if tolpixel == 0:
            return h
        hnorm = h / tolpixel
        return hnorm
    def histgramaAcumulativo(self):
        h = self.histogramaImagen()
        hacum = np.zeros(256)
        suma = 0
        for i in range(256):
            suma += h[i]
            hacum[i] = suma
        return hacum
    def histogramaAcumulativoNormalizado(self):
        h = self.histogramaImagen()
        total = np.sum(h)
        if total == 0:
            return h
        hnorm = h / total
        hacumnorm = np.zeros(256)
        suma = 0
        for i in range(256):
            suma += hnorm[i]
            hacumnorm[i] = suma
        return hacumnorm
    def cambioIluminacion(self, c):
        imagenModificada = np.copy(self.imagenGris)
        a = imagenModificada.shape
        x = a[0]
        y = a[1]

        for i in range(x):
            for j in range(y):
                for canal in range(3):
                    nuevovalor = int(imagenModificada[i, j][canal]) + c
                    nuevovalor = max(0, min(255, nuevovalor))
                    imagenModificada[i, j][canal] = nuevovalor

        return imagenModificada
        #self.imagenGris = np.copy(self.imagenColor)
        ## Constante de máximo nivel de gris
        #Pmax = 255
        # Crear una copia como float para aplicar la fórmula
        #imagen_float = self.imagenGris.astype(np.float32)
        # Aplicar la fórmula a cada canal (R, G, B) ya que es una imagen en color con tonos grises
        #iluminada = c * (Pmax - imagen_float)
        # Asegurar que los valores estén en el rango [0, 255]
        #iluminada = np.clip(iluminada, 0, 255).astype(np.uint8)
        # Guardar la imagen resultante en self.imagenGris, si deseas mantenerla
        #self.imagenGris = iluminada
        #return iluminada
    def cambioContraste(self,k):
        imagenModificada = np.copy(self.imagenGris)
        a = imagenModificada.shape
        x = a[0]
        y = a[1]

        for i in range(x):
            for j in range(y):
                for canal in range(3):
                    pixel = int(imagenModificada[i, j][canal])
                    nuevovalor = k * (pixel - 128) + 128
                    nuevovalor = max(0, min(255, int(nuevovalor)))
                    imagenModificada[i, j][canal] = nuevovalor

        return imagenModificada

    def autoContraste(self):

        imagen = self.imagenGris[:, :, 0].astype(np.float64)

        min_val = np.min(imagen)
        max_val = np.max(imagen)

        if max_val - min_val == 0:
            imgContraste = np.zeros_like(imagen)
        else:
            imgContraste = (imagen - min_val) * (255.0 / (max_val - min_val))

        imgContraste = np.clip(imgContraste, 0, 255).astype(np.uint8)
        imgContraste = cv2.merge([imgContraste] * 3)

        return imgContraste

    def contraste_s(self, smax, smin):
        if self.imagenGris is None:
            self.calcularImagenGris()

        # Extraer solo un canal de la imagen gris
        imagen = self.imagenGris[:, :, 0].astype(np.uint8).flatten()

        # Calcular histograma
        hist, _ = np.histogram(imagen, bins=256, range=[0, 256])

        total_pixeles = imagen.size
        min_pixeles = int((smin / 100.0) * total_pixeles)
        max_pixeles = int((smax / 100.0) * total_pixeles)

        # Calcular nuevo mínimo
        acumulado = 0
        nuevo_min = 0
        for i in range(256):
            acumulado += hist[i]
            if acumulado >= min_pixeles:
                nuevo_min = i
                break

        # Calcular nuevo máximo
        acumulado = 0
        nuevo_max = 255
        for i in reversed(range(256)):
            acumulado += hist[i]
            if acumulado >= max_pixeles:
                nuevo_max = i
                break

        # Aplicar fórmula de estiramiento
        img_float = self.imagenGris[:, :, 0].astype(np.float32)
        contraste = (img_float - nuevo_min) * (255.0 / (nuevo_max - nuevo_min))
        contraste = np.clip(contraste, 0, 255).astype(np.uint8)
        contraste = cv2.merge([contraste] * 3)

        return contraste

    def compararYMostrar(self, imagen1, imagen2):
        tamaño1 = imagen1.shape[0] * imagen1.shape[1]
        tamaño2 = imagen2.shape[0] * imagen2.shape[1]

        if tamaño1 > tamaño2:
            titulo1 = "Más grande"
            titulo2 = "Más pequeña"
        elif tamaño2 > tamaño1:
            titulo1 = "Más pequeña"
            titulo2 = "Más grande"
        else:
            titulo1 = titulo2 = "Mismo tamaño"

        fig, axs = plt.subplots(1, 2, figsize=(12, 6))

        img1_rgb = cv2.cvtColor(imagen1, cv2.COLOR_BGR2RGB)
        img2_rgb = cv2.cvtColor(imagen2, cv2.COLOR_BGR2RGB)

        axs[0].imshow(img1_rgb)
        axs[0].set_title(titulo1)
        axs[0].axis('off')

        axs[1].imshow(img2_rgb)
        axs[1].set_title(titulo2)
        axs[1].axis('off')

        plt.show()

    def igualaTamanioCeros(self, A, B):
        fca = A.shape
        fcb = B.shape
        print(f'Tamaño A: {fca}, Tamaño B: {fcb}')

        fa = fca[0] - fcb[0]  # diferencia de filas
        ca = fca[1] - fcb[1]  # diferencia de columnas

        # Inicializar imagen ajustada con B
        B_ajustada = B

        # Ajustar filas
        if fa != 0:
            if fa > 0:
                fsup = fa // 2
                finf = fa - fsup
                fs = np.zeros((fsup, fcb[1], 3), dtype=np.uint8)
                fi = np.zeros((finf, fcb[1], 3), dtype=np.uint8)
                B_ajustada = np.vstack((fs, B_ajustada, fi))
            else:
                # Recortar filas
                fa = -fa
                fsup = fa // 2
                finf = fa - fsup
                B_ajustada = B_ajustada[fsup:-finf if finf != 0 else None, :, :]

        # Ajustar columnas
        if ca != 0:
            if ca > 0:
                csup = ca // 2
                cinf = ca - csup
                cs = np.zeros((B_ajustada.shape[0], csup, 3), dtype=np.uint8)
                ci = np.zeros((B_ajustada.shape[0], cinf, 3), dtype=np.uint8)
                B_ajustada = np.hstack((cs, B_ajustada, ci))
            else:
                # Recortar columnas
                ca = -ca
                csup = ca // 2
                cinf = ca - csup
                B_ajustada = B_ajustada[:, csup:-cinf if cinf != 0 else None, :]

        print(f'Nueva forma B ajustada: {B_ajustada.shape}')

        # Mostrar imágenes para comparar
        plt.subplot(1, 2, 1)
        plt.imshow(cv2.cvtColor(B, cv2.COLOR_BGR2RGB))
        plt.title("Original B")

        plt.subplot(1, 2, 2)
        plt.imshow(cv2.cvtColor(B_ajustada, cv2.COLOR_BGR2RGB))
        plt.title("B Ajustada a A")

        plt.tight_layout()
        plt.show()

        return B_ajustada

    def sumaImagenesGrises(self, A, B):
        A = A.astype(np.float64)
        B = B.astype(np.float64)

        s = A+B
        s = np.clip(s,0, 255).astype(np.uint8)
        return s

    def restaImagenesGrises(self, A, B):
        A = A.astype(np.float64)
        B = B.astype(np.float64)
        s = A - B
        s = np.clip(s, 0, 255).astype(np.uint8)
        return s
    
    def aplicaFiltroGris(self, h, fo, co):
        if self.imagenGris is None:
            self.calcularImagenGris()

        # Trabajar con un solo canal
        gris = self.imagenGris[:, :, 0].astype(np.float64)

        # Tamaño del filtro
        hf, hc = h.shape

        # Padding completo para FULL
        gris_padded = np.pad(gris,
                            ((hf - 1, hf - 1),
                            (hc - 1, hc - 1)),
                            mode='constant', constant_values=0)

        # Crear salida expandida
        filas, columnas = gris_padded.shape
        salida = np.zeros((filas, columnas))

        # Convolución manual considerando el origen
        for i in range(filas - hf + 1):
            for j in range(columnas - hc + 1):
                region = gris_padded[i:i + hf, j:j + hc]
                valor = np.sum(region * h)

                # Ajustar posición según origen del filtro
                salida[i + fo, j + co] = np.clip(valor, 0, 255)

        # Recortar la salida para quitar el padding sobrante
        salida = salida.astype(np.uint8)
        salida = salida[0:filas, 0:columnas]

        # Convertir a BGR para mantener formato
        salida_color = cv2.merge([salida] * 3)

        return salida_color





###############    #def aplicaFiltroGris(self,h, fo,co):
        """
            Aplica un filtro definido por la máscara h a la imagen en escala de grises.
            fo, co: fila y columna del centro del filtro (origen).
            """
        if self.imagenGris is None:
            self.calcularImagenGris()

        # Trabajar con un solo canal
        gris = self.imagenGris[:, :, 0].astype(np.float64)

        # Tamaño del filtro
        hf, hc = h.shape

        # Padding según posición del origen
        pad_arriba = fo
        pad_abajo = hf - fo - 1
        pad_izquierda = co
        pad_derecha = hc - co - 1

        # Aplicar padding (relleno con ceros)
        gris_padded = np.pad(gris, ((pad_arriba, pad_abajo), (pad_izquierda, pad_derecha)), mode='constant',
                             constant_values=0)

        # Crear imagen de salida
        salida = np.zeros_like(gris)

        # Convolución manual
        filas, columnas = gris.shape
        for i in range(filas):
            for j in range(columnas):
                region = gris_padded[i:i + hf, j:j + hc]
                valor = np.sum(region * h)
                salida[i, j] = np.clip(valor, 0, 255)

        # Convertir a uint8 y duplicar canal para mantener formato BGR
        salida = salida.astype(np.uint8)
        salida_color = cv2.merge([salida] * 3)

        return salida_color

i=Timagenes()
imagen=i.cargarImagen('tiburon.jpg')
#cv2.imshow('tiburon',imagen)
cara=imagen[2:200,200:400]
#cv2.imshow('cara',cara)
#cv2.waitKey()
#cv2.destroyAllWindows()

print(imagen.shape)
print(imagen[10,10])
print(imagen[10,10][0])
print(cara[100,100])

h = i.histogramaImagen()
x = np.arange(256)
#plt.plot(x,h)
#plt.show()
#hnorm = i.histogramaNormalizado()
#plt.plot(x, hnorm * 100)
#plt.title('Histograma Normalizado')
#plt.show()
#im3= cv2.cvtColor(imagen,cv2.COLOR_BGR2RGB)
#plt.subplot(1,2,1)
#plt.plot(x,h)
#plt.title('Histograma')
#plt.subplot(1,2,2)
#plt.plot(x,hnorm*100)
#plt.title('Histograma Normalizado')
#plt.show()

gris = i.calcularImagenGris()
#cv2.imshow('Gris',gris)
#cv2.waitKey()
#cv2.destroyAllWindows()

#hacum = i.histgramaAcumulativo()
#plt.plot(x, hacum)
#plt.title("Histograma Acumulativo")
#plt.show()
#hacumnorm = i.histogramaAcumulativoNormalizado()
#plt.plot(x, hacumnorm)
#plt.title('Histograma Acumulativo Normalizado')
#plt.show()
#plt.subplot(1,2,1)
#plt.plot(x,hacum)
#plt.title('Histograma Acumulativo')
#plt.subplot(1,2,2)
#plt.plot(x,hacumnorm)
#plt.title('Histograma Acumulativo Normalizado')
#plt.show()
#gris = i.calcularImagenGris()
#cv2.imshow('Gris', gris)
#cv2.waitKey()
#cv2.destroyAllWindows()

# Aplicar cambio de iluminación con constante c=0.8 (por ejemplo)
#gris_iluminado = i.cambioIluminacion(50)
#cv2.imshow('Iluminado', gris_iluminado)
#cv2.waitKey()
#cv2.destroyAllWindows()

########## CAMBIO DE LUMINOSIDAD
#cambio_claro = i.cambioIluminacion(255)
#cambio_oscuro = i.cambioIluminacion(60)

#cv2.imshow("Imagen Aclarada", cambio_claro)
#cv2.imshow("Imagen Oscurecida", cambio_oscuro)
#cv2.waitKey(0)
#cv2.destroyAllWindows()
# Aplicar cambio de iluminación (más clara)
#imagen_iluminada = i.cambioIluminacion(60)

# Aplicar cambio de contraste
#imagen_contraste = i.cambioContraste(1.5)  # Mayor contraste

# Convertir imágenes a RGB para mostrar con matplotlib
#gris_rgb = cv2.cvtColor(gris, cv2.COLOR_BGR2RGB)
#iluminada_rgb = cv2.cvtColor(imagen_iluminada, cv2.COLOR_BGR2RGB)
#contraste_rgb = cv2.cvtColor(imagen_contraste, cv2.COLOR_BGR2RGB)
#plt.figure(figsize=(12, 4))

#plt.subplot(1, 3, 1)
#plt.imshow(gris)
#plt.title('Imagen Gris')
#plt.axis('off')

#plt.subplot(1, 3, 2)
#plt.imshow(iluminada_rgb)
#plt.title('Iluminación')
#plt.axis('off')

#plt.subplot(1, 3, 3)
#plt.imshow(contraste_rgb)
#plt.title('Contraste')
#plt.axis('off')

#plt.tight_layout()
#plt.show()

#Contraste
#contraste_alto = i.cambioContraste(4.5)
#contraste_bajo = i.cambioContraste(0.5)
#gris_rgb = cv2.cvtColor(gris, cv2.COLOR_BGR2RGB)
#alto_rgb = cv2.cvtColor(contraste_alto, cv2.COLOR_BGR2RGB)
#bajo_rgb = cv2.cvtColor(contraste_bajo, cv2.COLOR_BGR2RGB)


#imagen_contraste_expandido = i.autoContraste()
#expandido_rgb = cv2.cvtColor(imagen_contraste_expandido, cv2.COLOR_BGR2RGB)

####################

#plt.figure(figsize=(10, 4))
#plt.subplot(1, 2, 1)
#plt.imshow(gris_rgb, cmap='gray')
#plt.title("Imagen Original")
#plt.axis('off')

#plt.subplot(1, 2, 2)
#plt.imshow(expandido_rgb, cmap='gray')
#plt.title("Auto Contraste")
#plt.axis('off')
#########################################
# Convertir imágenes a RGB para mostrarlas en matplotlib
#original_rgb = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)

#gris = i.calcularImagenGris()
#gris_rgb = cv2.cvtColor(gris, cv2.COLOR_BGR2RGB)

# Aumentar contraste con estiramiento lineal
#imagen_contraste_expandido = i.autoContraste()
#expandido_rgb = cv2.cvtColor(imagen_contraste_expandido, cv2.COLOR_BGR2RGB)

# Aumentar contraste despreciando 1% de píxeles por cada lado
#contraste_suave = i.contraste_s(smax=1, smin=1)
#suave_rgb = cv2.cvtColor(contraste_suave, cv2.COLOR_BGR2RGB)

# Mostrar comparación con matplotlib (4 imágenes)
#plt.figure(figsize=(18, 5))

#plt.subplot(1, 3, 1)
#plt.imshow(original_rgb)
#plt.title("Imagen Original")
#plt.axis('off')

#plt.subplot(1, 3, 2)
#plt.imshow(expandido_rgb, cmap='gray')
#plt.title("Auto Contraste")
#plt.axis('off')

#plt.subplot(1, 3, 3)
#plt.imshow(suave_rgb, cmap='gray')
#plt.title("Contraste smax/smin")
#plt.axis('off')

####################################################
#timg = Timagenes()
#img1 = timg.cargarImagen('tiburon.jpg')
#img2 = timg.cargarImagen('contra.jpg')

#timg.compararYMostrar(img1, img2)


#I1 = Timagenes()
#I2 = Timagenes()
#imagen1 = I1.cargarImagen('tiburon.jpg')
#g1 = I1.calcularImagenGris()
#imagen2 = I2.cargarImagen('contra.jpg')
#g2 = I2.calcularImagenGris()
#a,b = I1.igualaTamanioCeros(g1,g2)
#plt.subplot(1,2,1)
#plt.imshow(a)
#plt.subplot(1,2,2)
#plt.imshow(b)
#plt.show()

# Crear instancia y cargar imagen principal
#i = Timagenes()
#imagen = i.cargarImagen('tiburon.jpg')
#if imagen is None:
#    raise FileNotFoundError("No se pudo cargar 'tibuton.jpg'")

# Comparación de imágenes ajustadas
#img2 = i.cargarImagen('contra.jpg')
#if img2 is None:
#    raise FileNotFoundError("No se pudo cargar 'contra.jpg'")

# Usamos la función que no debe cambiar
#img2_ajustada = i.igualaTamanioCeros(imagen, img2)

# Convertir imágenes a RGB para mostrar con matplotlib
#img1_rgb = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)
#img2_rgb = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)
#img2_adj_rgb = cv2.cvtColor(img2_ajustada, cv2.COLOR_BGR2RGB)

#plt.figure(figsize=(15, 5))

#plt.subplot(1, 2, 1)
#plt.imshow(img1_rgb)
#plt.title("Imagen A (Original)")
#plt.axis('off')

#plt.subplot(1, 2, 2)
#plt.imshow(img2_adj_rgb)
#plt.title("Imagen B Ajustada")
#plt.axis('off')
#plt.tight_layout()


#a,b = I1.igualaTamanioCeros(imagen, img2)
#s = i.sumaImagenesGrises(a,b)
#plt.subplot(1,2,1)
#lt.imshow(s)
#r = i.restaImagenesGrises(a,b)
#plt.subplot(1,2,2)
#plt.imshow(r)
#lt.show()

#################################################################### filtro resolucion aumentada##############################################
i = Timagenes()
i.cargarImagen("tiburon.jpeg")
i.calcularImagenGris()

kernel = np.ones((5,5)) / 25

# Aplicar filtro FULL con distinto origen
filtrada_centro = i.aplicaFiltroGris(kernel, fo=1, co=1)   
filtrada_esquina = i.aplicaFiltroGris(kernel, fo=0, co=0)  

# Mostrar comparación
gris_rgb = cv2.cvtColor(i.imagenGris, cv2.COLOR_BGR2RGB)
centro_rgb = cv2.cvtColor(filtrada_centro, cv2.COLOR_BGR2RGB)
esquina_rgb = cv2.cvtColor(filtrada_esquina, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(15, 6))
plt.subplot(1, 3, 1)
plt.imshow(gris_rgb, cmap='gray')
plt.title("Imagen Original en Gris")
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(centro_rgb, cmap='gray')
plt.title("Filtro FULL - Origen (1,1) centro")
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(esquina_rgb, cmap='gray')
plt.title("Filtro FULL - Origen (0,0) esquina")
plt.axis('off')

plt.tight_layout()
plt.show()

############## nuevos comandos agregar######
