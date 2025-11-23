\textbf{Resumen}

Este trabajo aplica modelos de mezcla gaussiana bayesianos para segmentar a 200 clientes del conjunto de datos \emph{Mall Customers}, a partir de su edad, ingreso anual y \emph{Spending Score}. El diseño es observacional y de corte transversal, con énfasis en análisis exploratorio y modelamiento probabilístico. Primero se estima un GMM con número fijo de componentes $K = 2, 3, 4, 5$ mediante MCMC en Stan, comparando modelos con PSIS--LOO; el mejor desempeño predictivo se obtiene para $K = 5$. Luego se ajusta un modelo de mezcla con Proceso de Dirichlet (DP--GMM) para inferir la distribución posterior del número de clústeres, encontrando que $K = 5$ concentra cerca del 50% de probabilidad, con soporte adicional para $K = 4$ y $K = 6$. A partir de las medias posteriores en escala original se caracterizan los segmentos (edad, ingreso y gasto) y se definen cinco \`\`personas'' de marketing, proponiendo lineamientos de producto, precio y canal específicos para cada grupo.

\textbf{Palabras clave:} segmentación de clientes, mezclas gaussianas, Proceso de Dirichlet, modelos bayesianos, PSIS--LOO, marketing.

\textbf{Introducion}

La segmentación de clientes es una herramienta central en marketing, porque permite diseñar estrategias diferenciadas según el comportamiento y las características de distintos grupos de consumidores. En el contexto de un centro comercial, saber qué tipos de clientes lo frecuentan, cuáles concentran mayor potencial de gasto y cuáles requieren incentivos específicos es clave para asignar recursos de promoción, diseñar programas de fidelización y decidir el portafolio de tiendas y servicios.

En este estudio se utiliza la base \texttt{Mall\_Customers}, que contiene información de 200 clientes de un centro comercial, con las variables \texttt{CustomerID}, \texttt{Gender}, \texttt{Age}, \texttt{Annual Income (k\$)} y \texttt{Spending Score (1--100)}. El análisis se centra en las tres variables numéricas clave: edad, ingreso anual y \emph{Spending Score}, que combinan características sociodemográficas con comportamiento de gasto. Un resumen descriptivo muestra que la edad media es cercana a 39 años (rango 18--70), el ingreso anual promedio ronda los 60 mil dólares (rango 15--137 mil) y el \emph{Spending Score} se distribuye ampliamente entre 1 y 99, con media cercana a 50. Las correlaciones entre edad, ingreso y \emph{Spending Score} son en general bajas, salvo una relación negativa moderada entre edad y gasto, lo que sugiere patrones de consumo heterogéneos.

El problema estadístico principal es determinar cuántos segmentos de clientes describen mejor la estructura de la base y cómo caracterizarlos de manera que resulten útiles para la toma de decisiones de marketing. Para ello se plantea un enfoque bayesiano de segmentación basado en modelos de mezcla gaussiana, que representan la población de clientes como una combinación de varios subgrupos (clústeres) con patrones de edad, ingreso e intensidad de gasto diferenciados, incorporando explícitamente la incertidumbre sobre los parámetros y sobre el número de clústeres.

El alcance del trabajo incluye: (i) un análisis descriptivo y control de calidad de los datos; (ii) el ajuste de modelos de mezcla gaussiana con $K$ fijo para $K = 2, 3, 4$ y $5$ componentes, seleccionando el número de clústeres mediante criterios predictivos bayesianos; (iii) la estimación de un modelo de mezcla gaussiana con Proceso de Dirichlet para inferir la distribución posterior del número efectivo de clústeres; y (iv) la integración de ambos enfoques para definir perfiles de clientes y proponer acciones de marketing. Entre las principales limitaciones se encuentran el tamaño moderado de la muestra, el uso de un conjunto de datos clásico y no de registros administrativos reales, y la disponibilidad de solo tres variables, sin información adicional sobre frecuencia de visitas, categorías de gasto o canales digitales.

\section{Marco teórico y revisión de literatura}

\subsection{Segmentación de clientes en marketing}

La segmentación de clientes busca dividir el mercado en grupos relativamente homogéneos para diseñar estrategias diferenciadas de producto, precio, comunicación y canales. En \emph{retail} y centros comerciales suele trabajarse con variables sociodemográficas (edad, género, ingreso) y de comportamiento (gasto, respuesta a promociones). Una buena segmentación debe generar segmentos medibles, suficientemente grandes, diferenciables entre sí y accionables desde el punto de vista de marketing.

\subsection{Modelos de mezcla y \emph{model-based clustering}}

En el enfoque de \emph{model-based clustering}, se asume que los datos provienen de una mezcla de distribuciones, típicamente normales, donde cada componente representa un segmento latente. En un modelo de mezcla gaussiana con $K$ componentes, el vector estandarizado de características de cada cliente $$
\mathbf{x}_i = (\text{Edad}, \text{Ingreso}, \text{Spending Score})
$$ se modela como $$
\mathbf{x}_i \sim \sum_{k=1}^{K} \theta_k \, \mathcal{N}(\mu_k, \Sigma_k),
$$ donde $\theta_k$ es la proporción del clúster $k$, $\mu_k$ su media y $\Sigma_k$ su matriz de covarianzas. Este enfoque permite capturar correlaciones entre variables y asignar probabilísticamente cada cliente a los clústeres, superando limitaciones de métodos puramente geométricos como $k$-means cuando los grupos no son esféricos ni linealmente separables.

\subsection{Enfoque bayesiano para mezclas gaussianas}

En el enfoque bayesiano, los parámetros de la mezcla se tratan como aleatorios y se les asignan distribuciones a priori. En este trabajo se usa, en variables estandarizadas, una estructura típica:

\begin{itemize}
  \item $\boldsymbol{\theta} \sim \operatorname{Dirichlet}(1,\ldots,1)$, que no favorece ningún clúster a priori.
  \item $\mu_k \sim \mathcal{N}(0, I)$, coherente con media $0$ y varianza $1$.
  \item $\Sigma_k = L_k L_k^{\top}$, con desviaciones estándar $\tau_k \sim \operatorname{LogNormal}(0, 0.5)$ y un prior LKJ para las matrices de correlación.
\end{itemize}

La inferencia se realiza mediante MCMC en Stan, obteniendo la distribución posterior de $\boldsymbol{\theta}$, $\mu_k$ y $\Sigma_k$. Esto permite cuantificar la incertidumbre en los parámetros de cada segmento y comparar distintos valores de $K$ con criterios predictivos bayesianos como PSIS--LOO/LOOIC, en lugar de depender solo de decisiones \emph{ad hoc} sobre el número de clústeres.

\subsection{Proceso de Dirichlet y mezclas infinitas}

Los modelos de mezcla con $K$ fijo obligan a decidir de antemano cuántos clústeres considerar. El Proceso de Dirichlet (DP) ofrece una alternativa no paramétrica al definir una distribución a priori sobre distribuciones: $$
G \sim \operatorname{DP}(\alpha, H),
$$ donde $\alpha$ es un parámetro de concentración y $H$ una distribución base. Al usar este proceso como prior sobre los parámetros de los componentes $\theta_k = (\mu_k, \Sigma_k)$, se obtiene un modelo de mezcla gaussiana con número potencialmente infinito de componentes (DP--GMM), pero en los datos solo se activan un número finito de clústeres. El parámetro $\alpha$ controla cuántos grupos se esperan a priori: valores pequeños favorecen pocos clústeres grandes y valores grandes permiten más clústeres pequeños. En este estudio, el DP--GMM se utiliza para obtener la distribución posterior del número efectivo de clústeres $K$ y valorar qué cantidad de segmentos es más compatible con los datos.

\subsection{Hipótesis de investigación}

Con base en lo anterior, el trabajo se apoya en tres ideas centrales:

\begin{itemize}
  \item La población de clientes del centro comercial puede describirse mediante un número reducido de segmentos diferenciados en términos de edad, ingreso anual y \emph{Spending Score}, identificables con modelos de mezcla gaussiana.
  \item La combinación de un GMM con $K$ fijo y un DP--GMM debe producir evidencia coherente sobre un rango acotado de valores de $K$, proporcionando una base estadística sólida para la decisión sobre cuántos segmentos considerar.
  \item Los segmentos identificados deben ser lo suficientemente distintos en sus patrones de edad, ingreso e intensidad de gasto como para derivar lineamientos diferenciados de producto, precio y comunicación para cada grupo.
\end{itemize}

\section{justificacion}

En primer lugar se implementó un modelo de mezcla gaussiana bayesiano con $K$ fijo en Stan porque el problema requiere estimar mezclas con matrices de covarianza completas y \emph{priors} de correlación tipo LKJ, lo que genera espacios de parámetros altamente correlacionados y no conjugados. En este contexto, los esquemas clásicos de Gibbs/Metropolis de JAGS suelen mezclar peor y son más sensibles al problema de cambio de etiquetas, mientras que Stan, mediante muestreo hamiltoniano (NUTS), aprovecha gradientes, explora el espacio de parámetros de forma más eficiente y produce cadenas con mejores diagnósticos. Además, la integración directa con el paquete \texttt{loo} facilita calcular PSIS--LOO y LOOIC, comparando de forma consistente los modelos con $K = 2, 3, 4$ y $5$ y justificando la elección del número de clústeres desde la evidencia predictiva bayesiana.

En segundo lugar se utilizó un modelo de mezcla gaussiana con Proceso de Dirichlet (DP--GMM) implementado con herramientas ya disponibles en R, porque el objetivo era obtener la distribución posterior del número efectivo de clústeres sin fijar $K$ a priori. Dado que la base \texttt{Mall\_Customers} es de tamaño moderado pero presenta patrones de gasto heterogéneos, un enfoque no paramétrico permite que el propio modelo determine cuántos segmentos se activan en los datos, controlados por el parámetro de concentración del DP. Esta solución evita programar desde cero un DP en Stan o JAGS, reduce la complejidad computacional y entrega de forma directa una distribución sobre $K$ que complementa y contrasta la selección de modelos realizada en la Persona 1.

En tercer lugar se integran los resultados de las dos aproximaciones anteriores con el propósito de traducirlos a recomendaciones de marketing. Primero, se toma la coincidencia entre el mejor modelo con $K$ fijo según PSIS--LOO y los valores de $K$ con mayor probabilidad posterior en el DP--GMM como respaldo estadístico para trabajar con un número reducido de segmentos alrededor de cinco. Luego, a partir de los promedios de edad, ingreso y \emph{Spending Score} por clúster y de las asignaciones de clientes, se construyen perfiles o \`\`personas'' de clientes y se vinculan con posibles acciones de producto, precio, comunicación y fidelización. De este modo, la Persona 3 justifica el paso desde el modelamiento bayesiano a propuestas concretas de segmentación y gestión comercial para el centro comercial analizado.

\section{Objetivos}

\subsection\*{Objetivo general}

Comprender cuántos segmentos de clientes ($K$) se pueden distinguir en la base \texttt{Mall\_Customers} y cómo son sus perfiles en términos de edad, ingreso anual y \emph{Spending Score}, utilizando modelos de mezcla gaussiana bayesianos (GMM con $K$ fijo en Stan y DP--GMM) para apoyar decisiones concretas de segmentación y marketing.

\subsection\*{Objetivos específicos}

\begin{enumerate}
  \item Describir y limpiar la base \texttt{Mall\_Customers}, comprobando que los identificadores sean únicos y que no haya valores faltantes ni duplicados, y revisando cómo se distribuyen edad, ingreso anual y \emph{Spending Score}.

  \item Ajustar modelos de mezcla gaussiana bayesianos con número fijo de componentes $K = 2, 3, 4, 5$ en Stan y comparar su desempeño mediante PSIS--LOO/LOOIC, para elegir el valor de $K$ que mejor predice el comportamiento de los clientes.

  \item Aplicar un modelo de mezcla gaussiana con Proceso de Dirichlet (DP--GMM) sobre las mismas variables, de modo que el propio modelo aprenda cuántos clústeres se activan en los datos y se obtenga la distribución posterior del número efectivo de segmentos $K$.

  \item Poner en común la evidencia de los modelos con $K$ fijo y del DP--GMM para decidir un número razonable de segmentos, caracterizar cada clúster en términos de edad, ingreso e intensidad de gasto, y traducir esos clústeres en ``personas'' de marketing con lineamientos iniciales de acción para el centro comercial.
\end{enumerate}

\section{Metodología}

\subsection{Datos y diseño del estudio}

Se trabaja con la base \texttt{Mall\_Customers}, que contiene 200 clientes y cinco variables: un identificador (\texttt{CustomerID}), género, edad, ingreso anual en miles de dólares y \emph{Spending Score} (1--100). El estudio es observacional y de corte transversal: cada cliente se observa una sola vez.

En R se cargó el archivo, se verificó la dimensión de la base y los nombres de las variables, y se revisó la calidad de los datos (valores faltantes, filas duplicadas e identificadores repetidos). No se encontraron NA ni duplicados, por lo que no fue necesaria imputación. Luego se obtuvieron resúmenes numéricos y gráficos para caracterizar la distribución de edad, ingreso y \emph{Spending Score} y motivar el uso de modelos de mezcla.

\subsection{Mezcla gaussiana bayesiana con $K$ fijo (modelo en Stan)}

Primero se construyó la matriz de características con las tres variables numéricas (edad, ingreso anual y \emph{Spending Score}) y se estandarizaron (media 0 y varianza 1). Sobre estas variables se formuló un modelo de mezcla gaussiana con $K$ componentes fijos: $$
\mathbf{x}_i \sim \sum_{k=1}^{K} \theta_k \, \mathcal{N}(\mu_k, \Sigma_k),
$$ donde $\theta_k$ es el peso del clúster $k$, $\mu_k$ su media y $\Sigma_k$ su matriz de covarianzas.

En Stan se especificaron \emph{priors} Dirichlet para $\boldsymbol{\theta}$, normales para las medias (consistentes con la estandarización) y una descomposición de $\Sigma_k$ en desviaciones estándar y matriz de correlaciones con prior LKJ. Se ajustaron modelos para $K = 2, 3, 4, 5$ mediante MCMC.

Para cada $K$ se extrajo la log-verosimilitud por observación y, con el paquete \texttt{loo}, se calcularon PSIS--LOO y LOOIC. La función \texttt{loo\_compare} permitió ordenar los modelos y seleccionar el valor de $K$ con mejor desempeño predictivo fuera de muestra. Del modelo elegido se obtuvieron los pesos de mezcla, las medias y covarianzas posteriores y la asignación de cada cliente al clúster con mayor probabilidad posterior.

\subsection{Mezcla gaussiana con Proceso de Dirichlet (DP--GMM)}

En una segunda etapa se aplicó un modelo de mezcla gaussiana con Proceso de Dirichlet (DP--GMM) sobre las mismas variables estandarizadas, utilizando la implementación \texttt{DirichletProcessMvnormal}. Este enfoque asume una mezcla con número potencialmente infinito de componentes, controlada por un parámetro de concentración $\alpha$ y una distribución base $H$.

Se inicializó el proceso con \texttt{X\_scaled} y se ajustó mediante la función \texttt{Fit}, generando muestras MCMC de los pesos de mezcla. Para cada iteración se contó cuántos pesos eran mayores a un umbral (por ejemplo, 0.01), obteniendo así una muestra del número efectivo de clústeres $K_{\text{eff}}$. Con esta muestra se construyó la distribución posterior empírica de $K$, que se resumió en una tabla de probabilidades y en un histograma para identificar la moda y el rango de valores de $K$ más compatibles con los datos.

\subsection{Síntesis de modelos y construcción de segmentos de marketing}

En la etapa final se integraron los resultados de los dos modelos. Primero, se comparó el valor de $K$ seleccionado por PSIS--LOO en la mezcla con $K$ fijo con la moda y el rango de mayor probabilidad de la distribución posterior de $K$ del DP--GMM, evaluando si ambos coinciden en torno a un mismo número de segmentos.

Luego, tomando el modelo con $K$ fijo elegido, se construyó una tabla de perfiles por clúster con el tamaño del grupo y las medias de edad, ingreso y \emph{Spending Score} en escala original. Estas medias se categorizaron en niveles bajo/medio/alto usando cuantiles globales y, con reglas tipo \texttt{case\_when}, se asignaron etiquetas intuitivas a cada grupo (por ejemplo, segmentos de alto gasto, clientes en riesgo, segmentos mixtos). Finalmente, a cada segmento se le asociaron lineamientos preliminares de producto, precio y comunicación, de modo que los clústeres estadísticos se traduzcan en propuestas de segmentación accionables para el centro comercial.

\section{Resultados}

\subsection{Calidad de datos y descripción inicial}

La base \texttt{Mall\_Customers} contiene 200 clientes y cinco variables: \texttt{CustomerID}, \texttt{Gender}, \texttt{Age}, \texttt{Annual Income (k\$)} y \emph{Spending Score} (1--100). El control de calidad confirma que no hay valores perdidos, no hay filas duplicadas y \texttt{CustomerID} es un identificador único, por lo que no fue necesario eliminar registros ni imputar datos. Esto garantiza que los resultados posteriores se basan en la información completa disponible.

En términos descriptivos, la edad media es cercana a 39 años (rango 18--70), el ingreso anual promedio ronda los 60 mil dólares (rango aproximado 15--137 k\$) y el \emph{Spending Score} se distribuye casi por todo el rango 1--99, con media cercana a 50. Es decir, la base combina clientes jóvenes y mayores, con niveles de ingreso que van de bajos a muy altos y niveles de gasto muy heterogéneos. La matriz de correlaciones muestra que el ingreso anual casi no se asocia con la edad ni con el \emph{Spending Score}, mientras que sí aparece una relación negativa moderada entre edad y gasto (los clientes más jóvenes tienden a tener puntajes de gasto más altos). Esta combinación de alta variabilidad en el gasto y correlaciones débiles entre las variables respalda el uso de modelos de mezcla: es razonable suponer que detrás de esta heterogeneidad hay varios segmentos latentes de comportamiento de consumo.

\subsubsection{Mezcla gaussiana bayesiana con𝐾fijo}

Para determinar cuántos segmentos considerar en la mezcla gaussiana con $K$ fijo, se trabajó sobre las tres variables numéricas estandarizadas (edad, ingreso anual y \emph{Spending Score}). Sobre estos datos se ajustaron modelos de mezcla gaussiana bayesiana con $K = 2, 3, 4, 5$ componentes en Stan, usando priors Dirichlet para los pesos de mezcla y priors sobre medias y covarianzas coherentes con la estandarización de las variables.

La comparación entre modelos se hizo con PSIS--LOO, resumiendo el desempeño en el LOOIC (más bajo es mejor). La Figura\~1 muestra los valores obtenidos: el modelo con $K = 2$ tiene un LOOIC $\approx 1625.6$, el de $K = 3$ $\approx 1482.2$, el de $K = 4$ $\approx 1464.5$ y el de $K = 5$ $\approx 1415.2$. Se observa una mejora importante al pasar de 2 a 3 componentes, una mejora adicional al pasar a 4, y una reducción clara al llegar a 5 componentes.

Dado que las diferencias de LOOIC entre el modelo de 5 componentes y los demás superan ampliamente el umbral habitual de 2 unidades, se considera que $K = 5$ ofrece un desempeño predictivo sustancialmente mejor que $K = 2, 3, 4$.

Aunque el desempeño predictivo favorece claramente el modelo con $K = 5$, los diagnósticos MCMC muestran que algunos parámetros de mezcla (en particular varios pesos $\theta_k$ y elementos de $\Sigma_k$) presentan $\hat{R}$ ligeramente por encima de $1.01$ y tamaños efectivos reducidos. Este comportamiento es típico en modelos de mezcla, donde el problema de cambio de etiqueta hace que las cadenas tarden en explorar todas las permutaciones de los clústeres. Por ello, la interpretación numérica fina de cada parámetro debe tomarse con cautela; sin embargo, las cantidades predictivas agregadas (log-verosimilitud por observación y LOOIC), que son las que se usan para comparar modelos, se estiman de forma estable.

Además, los diagnósticos de PSIS--LOO (valores de Pareto-$k$ en rango aceptable) indican que la aproximación es fiable. A partir de esta evidencia, se toma $K = 5$ como número de segmentos para la mezcla gaussiana con $K$ fijo que se analizará en las secciones siguientes.

Figura 1. Comparación de modelos GMM por LOOIC.

Tabla X. Distribución posterior aproximada del número efectivo de clústeres K

| K | Probabilidad posterior aproximada | Comentario |
|--------------------:|:-----------------------:|--------------------------|
| 5 | 0.53 | Moda posterior |
| 6 | 0.25 | Soporte adicional |
| 4 | 0.14 | Alternativa plausible |
| Otros (1, 2, 3, 7, 8, 9) | 0.08 | Probabilidad conjunta muy baja |

