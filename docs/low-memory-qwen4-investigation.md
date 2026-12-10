# Qwen4-35B-A3B: investigação de execução com memória limitada

Status: investigação; sem alterações no core/loader/kernels do ArcAngel. Um probe independente foi adicionado em tests/level-zero-external-mmap/.
Branch: `investigation/low-memory-qwen4`
Objetivo: executar o UD-Q2_K_XL na Intel Arc B580 (12 GB), com orçamento aproximado de 11–11,5 GB de VRAM e 10 GB de RAM disponível para o processo/sistema, preservando desempenho útil.

## Objetivo prático

- Fazer o Qwen4-35B-A3B carregar e gerar de forma estável dentro dos limites de memória.
- Meta de desempenho desejada: aproximadamente 40 tok/s ou mais, com prefill aceitável.
- Referências de comparação do usuário: KoboldCpp em torno de 25 tok/s; Inkling2 Mini como alternativa funcional e mais rápida em algumas condições.
- Não sacrificar qualidade/quantização sem necessidade.
- Preservar o comportamento atual do ArcAngel. A solução experimental deve ser opt-in.
- Não alterar o código antes de concluir o mapeamento dos caminhos de acesso e apresentar uma estratégia.

## Modelo e arquivos

- O modelo Q2 tem um shard principal de aproximadamente 16,2 GB e um segundo shard de aproximadamente 11,5 GB que contém a tabela `per_layer_token_embd.weight` (PLE/ngram).
- Os especialistas Q2 somam aproximadamente 12,8 GB segundo as notas de desempenho do projeto.
- O modelo principal inclui também pesos densos, mixers, embeddings, LM head e outros tensores. A soma aproximada discutida para o modelo principal é ~17 GB, mas o shard PLE é separado.
- A PLE é mapeada por `mmap`; o tamanho do arquivo não significa que todo o arquivo esteja residente em RAM. O acesso é por páginas e pode provocar page faults/cache misses.
- O objetivo não é necessariamente reduzir o tamanho no disco. É evitar manter todos os especialistas residentes em RAM pinned simultaneamente.

## Descobertas confirmadas no código/documentação atual

### Loader e memória host

- `GgufFile` é um leitor GGUF v3 somente leitura e mapeia o arquivo com `mmap`.
- `GgufFile::release(data, bytes)` usa `madvise(MADV_DONTNEED)` e `posix_fadvise(POSIX_FADV_DONTNEED)` para aconselhar o kernel a descartar páginas; não remove o mapeamento inteiro.
- No loader Qwen4, os especialistas são atualmente copiados/alocados em memória host pinned via `sycl::malloc_host`. O loader também pode executar o repack durante o carregamento.
- Depois da cópia, as páginas do tensor original podem ser liberadas do page cache via `release()`.
- Assim, o caminho atual mantém todos os pesos dos especialistas em alocações host pinned. Para Q2, isso representa aproximadamente 12,8 GB, antes de considerar PLE, processo, staging e outros buffers.
- `Q4_NO_CPU` desativa o cálculo MoE na CPU, mas não elimina a alocação pinned integral dos especialistas.
- `Q4_ZC` altera caminhos de staging/zero-copy, mas não elimina a exigência atual de manter os especialistas alocados no host.
- `Q4_HOST_ROUTE` existe, mas não é por si só uma solução de memória limitada: o caminho ainda depende das estruturas de pesos host existentes e de staging.

### Cache e execução GPU

- O ArcAngel já possui cache de especialistas quentes na VRAM, com admissão/atualização por demanda.
- `Q4_CACHE_SLOTS` controla slots de especialistas por camada.
- `Q4_STAGE` controla o staging; padrão documentado: 24 slots (mínimo 8).
- `Q4_MARGIN_MB` reserva margem de VRAM; padrão documentado: 320 MB.
- Existem buffers auxiliares para prompt, scratch, KV, ativações, MTP/speculação, roteamento e cópias. Portanto, 11–11,5 GB não podem ser tratados como orçamento exclusivo do cache de especialistas.
- O cache GPU e o armazenamento host de origem são mecanismos distintos. Hoje, o cache GPU não elimina a alocação pinned de todos os especialistas.
- O caminho fused utiliza tabelas de ponteiros host e caminhos de kernel que podem ler diretamente de memória host pinned em cache miss. Não é seguro substituir esses ponteiros por endereços mmap sem verificar os requisitos SYCL/Level Zero e os caminhos de kernel.

### Formatos de repack

- O código contém formatos internos ArcAngel, incluindo `IQ3_XXSR`, `IQ3_SR`, `IQ4_XSR`, `Q4_KE`, `Q5_KE`, `Q6_KE` e `Q6_KP`.
- Esses IDs/layouts são específicos do ArcAngel e não são tipos GGUF/ggml padrão interoperáveis em leitores genéricos.
- O repack descrito em `PERF.md` reorganiza os bytes em layouts mais adequados aos kernels; a intenção é preservar os valores quantizados, não aumentar a precisão ou a quantidade de pesos.
- O leitor GGUF atual precisa reconhecer os tipos/layouts internos se eles forem gravados no arquivo customizado.
- Um GGUF customizado com tipos privados exige metadados explícitos de formato/versão e validação pelo loader ArcAngel. Leitores GGUF genéricos podem rejeitá-lo.
- Um conversor offline precisa transmitir tensor por tensor/blocos, sem carregar o modelo inteiro na RAM.
- A PLE deve permanecer separada e sem cópia/repack desnecessário, se a estrutura do loader permitir.

## Arquitetura candidata (ainda não implementada)

1. **Repack offline:** converter os tensores de especialistas para os layouts ArcAngel já usados pelos kernels e gravá-los em um arquivo customizado no disco.
2. **Backing store mmap:** manter os tensores de especialistas customizados mapeados no arquivo, sem copiar todos para grandes alocações pinned.
3. **Staging pinned limitado:** copiar apenas especialistas necessários para buffers host pinned de tamanho limitado, quando exigido pela transferência SYCL.
4. **Cache GPU existente:** manter especialistas quentes na VRAM; buscar os restantes no backing store por demanda.
5. **Orçamento global:** reservar explicitamente VRAM para pesos densos, KV, scratch, ativações, MTP, staging e runtime antes de definir slots de cache.
6. **Modo opt-in:** ativar o novo comportamento por configuração experimental, mantendo o loader atual como padrão e fallback.

Importante: RAM e VRAM formam uma hierarquia prática de armazenamento para o modelo, mas não são uma memória fisicamente unificada. Têm endereços, latências, bandwidth e requisitos de transferência diferentes.

## Riscos e questões ainda abertas

- **Ponteiros nos kernels fused:** mapear precisamente `hptr_dev_`, `DCache`, `f_csrc_`, `k_router_topk`, `k_fgu5` e `k_fdown5`; identificar todos os pontos que pressupõem host pinned.
- **Mmap e SYCL:** verificar se páginas mmap comuns podem ser registradas para DMA/zero-copy no backend Intel usado. Não presumir que podem. Caso contrário, usar staging pinned limitado.
- **Cache miss:** avaliar se o staging limitado preserva sobreposição CPU/GPU e o paralelismo atual sem serializar o decode.
- **CPU MoE:** a implementação CPU documentada suporta um conjunto restrito de formatos. A compatibilidade dos formatos Q2 `IQ3_XXS`, `IQ3_S` e `IQ4_XS` com o fallback CPU precisa ser confirmada; não assumir que o caminho CPU atual consegue executar todos os especialistas Q2.
- **PLE sob pressão de RAM:** o page cache da tabela PLE pode competir com o backing store e o staging. A documentação registra degradação importante quando as páginas PLE deixam de estar em cache.
- **Loader/shards:** verificar como `f0_` e `f1_` são selecionados e como os nomes/metadata dos dois shards são validados antes de definir o nome/estrutura do arquivo custom.
- **Validação:** exigir teste de equivalência/correção (`test-forward` e testes de decode/graph relevantes) e comparar saídas com o baseline.
- **Performance:** medir cold e warm, prefill, TTFT e decode separadamente; repetir testes. Os números atuais do `PERF.md` usam o modo pinned atual e não comprovam a viabilidade do novo modo de baixa RAM.

## Referências do repositório

- `src/qwen4.cpp`: loader, repack, cache e kernels Qwen4.
- `src/qwen4.h`: estruturas/modelo e ownership.
- `src/gguf_file.cpp` e `src/gguf_file.h`: parser/mmap GGUF.
- `src/qwen4_cpu.cpp` e `src/qwen4_cpu.h`: fallback MoE CPU.
- `docs/qwen4.md`: documentação do modelo e requisitos.
- `PERF.md`: resultados e experimentos de desempenho, inclusive os efeitos de page cache da PLE.

## Próximas etapas de investigação

1. Mapear o fluxo completo dos ponteiros dos especialistas no caminho fused e no caminho de referência.
2. Identificar o ponto mínimo para substituir a origem pinned integral por backing store mmap + staging pinned limitado.
3. Verificar formatos Q2 e o fallback CPU, sem pressupor suporte.
4. Inspecionar ownership/lifetime de `f0_`/`f1_` para manter mapeamentos vivos enquanto os kernels os utilizarem.
5. Definir o formato custom e o conversor offline somente depois de confirmar os requisitos do runtime.
6. Apresentar plano de alteração pequeno e isolado antes de tocar no código-fonte.

## Regra de segurança do trabalho

Nenhuma alteração de código-fonte, build ou comportamento padrão deve ser feita durante esta fase de investigação. Documentar descobertas e incertezas. Qualquer mudança futura deve ser pequena, opt-in, testável e reversível.


## Atualização da investigação — fluxo fused, CPU MoE e repack (2026-12-09)

Esta seção registra descobertas verificadas diretamente nos arquivos atuais da branch `main`. Nenhum código-fonte foi alterado.

### 1. Fluxo dos ponteiros no caminho fused

Arquivos/trechos inspecionados: `src/qwen4.cpp`, especialmente `DCache`, `topk_body`, `k_ftopk2`, `k_fill`, `k_fgu5`, `k_fdown5` e a inicialização de `hptr_dev_`.

- `DCache::hp` é documentado no código como uma tabela de ponteiros para especialistas em memória host pinned.
- Na inicialização do Engine, é construída uma tabela host com três ponteiros por especialista: gate, up e down. Essa tabela é copiada para `hptr_dev_`, alocada com `sycl::malloc_device`.
- O roteamento/cache escolhe, por especialista, entre:
  - endereço do slot na cache VRAM, quando já está residente/admitido; ou
  - os ponteiros host da tabela `C.hp`, quando não está no cache.
- Portanto, os arrays `pg`, `pu` e `pd` enviados aos kernels podem apontar para VRAM ou para a origem host pinned, conforme o estado do cache.
- Em `k_fgu5`, quando o especialista foi admitido naquele passo, `csrc` indica as fontes host e o kernel copia linhas gate/up para o slot enquanto executa o cálculo; a região de down é copiada em grupos de trabalho próprios.
- `k_fdown5` consome os ponteiros `pd` selecionados. O fluxo fused não é simplesmente uma cópia host->device seguida de cálculo: ele sobrepõe/integra cópias e computação.
- `k_fill` também copia dados diretamente da origem host para slots do cache. O comentário do código explicita que a origem é pinned host memory e que os kernels fazem zero-copy reads nos caminhos correspondentes.

**Consequência para o desenho low-RAM:** substituir os ponteiros da origem por mmap cru não é uma alteração local de alocador. É necessário preservar a semântica de acesso esperada por todos os kernels que leem a origem host e pelos caminhos de cópia/admissão. O candidato mais conservador continua sendo manter o backing mmap e introduzir staging pinned limitado, mas ainda falta mapear todos os caminhos e medir o custo de serialização/overlap.

### 2. CPU MoE: incompatibilidade confirmada para o Q2 atual

Arquivo inspecionado: `src/qwen4_cpu.cpp`.

- `CpuMoe::supports(g, d)` exige AVX2, FMA e F16C.
- Para gate/up, aceita somente `Q4_KE` ou `Q5_KE`.
- Para down, aceita somente `Q4_KE`, `Q5_KE` ou `Q6_KE`.
- O código de `CpuMoe::run` lê os ponteiros de especialistas de `Layer` e executa kernels CPU próprios para esses layouts.
- No construtor do Engine, a criação de `CpuMoe` depende da compatibilidade de todos os formatos das camadas.

**Conclusão confirmada:** o fallback CPU atual não suporta os especialistas Q2 repacked como `IQ3_XXSR`, `IQ3_SR` e `IQ4_XSR`. Não se deve contar com CPU MoE como válvula de escape para esse modelo sem implementar e validar novos kernels/formats CPU. O caminho de baixa RAM deve ser pensado inicialmente como GPU + cache + origem em disco/staging, não como offload automático para CPU.

### 3. Repack: bytes preservados, mas layout muda

Arquivo inspecionado: `src/qwen4.cpp`, funções `repack_experts` e `repack_experts_k`.

- `repack_experts` reorganiza os planos/blocos dos formatos IQ3_XXS, IQ3_S e IQ4_XS. Os tamanhos por bloco usados no código são 98, 110 e 136 bytes, respectivamente.
- `repack_experts_k` reorganiza Q4_K/Q5_K/Q6_K em layouts internos Q4_KE/Q5_KE/Q6_KE.
- Os destinos são escritos em buffers de mesmo tamanho calculado por matriz; a transformação é uma reorganização de bytes para o layout consumido pelos kernels, não uma nova quantização.
- O loader atual escolhe esses repacks em runtime e grava os IDs internos em `Wt::ktype`.

**Implicação:** reutilizar as funções C++ existentes num conversor offline continua sendo preferível a reimplementar os detalhes binários em Python. Ainda é preciso projetar o writer e os metadados de identificação/versão do formato customizado.

### 4. GGUF e formatos internos: ponto a resolver antes do writer

Arquivos inspecionados: `src/gguf_file.cpp`, `src/gguf_file.h` e `src/quant.h`.

- O leitor GGUF valida cada tipo de tensor por `type_info()` antes de associar os dados.
- `src/gguf_file.h` declara explicitamente o leitor como read-only GGUF v3.
- `src/quant.h` reconhece alguns formatos internos/R, como `IQ3_XXSR`, `IQ3_SR`, `IQ4_XSR` e `Q4_KE` em partes do código, mas o `type_info()` do parser GGUF não os reconhece atualmente.
- A função `shape()` de `quant.h` também não equivale ao registro de tipos do parser; reconhecer um layout nos kernels não significa que o leitor GGUF aceite seu ID.

**Pergunta de arquitetura ainda aberta:** preservar o ID GGUF original e sinalizar por metadados que o payload está em layout ArcAngel, ou usar IDs privados e estender explicitamente o parser. A primeira opção evita que o cabeçalho declare um tipo GGUF incompatível com o payload, mas exige que o loader selecione a interpretação correta com base em metadados confiáveis. A segunda torna o tipo explícito, mas amplia a divergência do GGUF padrão. Não escolher ainda: primeiro verificar o dispatch completo de `type` versus `ktype`, validação de tamanhos e compatibilidade do writer.

### 5. Ownership e lifetime dos shards

Arquivo inspecionado: `src/qwen4.h` e o final do construtor de `Model` em `src/qwen4.cpp`.

- `Model` mantém `std::unique_ptr<GgufFile> f0_, f1_`.
- A tabela PLE permanece apontando para dados do segundo shard mapeado (`f1_`).
- O destrutor do Model espera a fila SYCL e libera as alocações registradas; os objetos `GgufFile` continuam sendo membros do Model e seus mapeamentos são liberados no destrutor próprio.
- Isso indica que o lifetime do mmap dos shards pode acompanhar o lifetime do Model, desde que novos ponteiros de especialistas não sobrevivam ao Model/às filas que os utilizam.

### 6. Plano de investigação atualizado

1. Mapear o caminho de referência além do fused e localizar todos os usos de `Wt::p`, `ktype`, `aux` e `aux2` para especialistas.
2. Mapear o uso de `hptr_dev_`/tabelas de ponteiros no kernel e todos os caminhos de cópia, incluindo `k_fill`, `k_fgu5`, `k_fdown5` e modo de referência.
3. Confirmar no backend Intel/Level Zero se há mecanismo suportado para registrar páginas mmap para acesso DMA/USM host; não assumir que `mmap` é equivalente a `malloc_host`.
4. Caso registro direto não seja suportado ou não seja vantajoso, desenhar staging pinned limitado com sincronização e sobreposição explícitas.
5. Só depois decidir entre metadados de layout customizado e IDs privados no GGUF; construir um teste pequeno de round-trip e validação de bytes antes de converter o modelo inteiro.
6. Manter CPU MoE fora do escopo inicial, salvo se houver motivo concreto para implementar suporte Q2.


## Atualização da investigação — caminhos de rota e importação de memória Level Zero (2026-12-09)

Esta atualização combina inspeção do código da branch `main` com consulta à especificação oficial Level Zero e à documentação Intel oneAPI. As afirmações de código abaixo foram verificadas no repositório; as de API estão identificadas como documentação externa. Nenhuma alteração de código-fonte foi feita.

### 1. Existem dois caminhos diferentes de rota fora do cache

No caminho batched/não-fused (`route_small` / `moe_b`):

- Sem `Q4_HOST_ROUTE`, os kernels recebem diretamente os ponteiros da cache GPU ou da memória host pinned.
- O comentário do código registra cerca de 11 GB/s para zero-copy nos layouts repacked.
- Com `Q4_HOST_ROUTE`, a CPU recebe os IDs dos especialistas, resolve os ponteiros e tenta copiar os especialistas selecionados para `stage_` na GPU.
- `Q4_STAGE` controla o número de especialistas no staging (padrão 24 no Engine).
- Quando o staging está cheio, o código ainda pode recorrer a ponteiros da origem pinned; `Q4_ZC` também força misses a usar leitura direta sem staging.
- O comentário do código afirma que, nesse caminho, leitura direta de host pelos kernels é aproximadamente 10x mais lenta que copiar via DMA e executar na VRAM.

**Importante:** `Q4_HOST_ROUTE` é uma alternativa do caminho batched/não-fused; não deve ser confundida com o caminho fused de decode. No caminho fused, `fused_moe` constrói `DCache` e usa `hptr_dev_`, `k_ftopk2`/seleção de especialistas e os kernels fused de gate-up/down. Portanto, não basta ativar `Q4_HOST_ROUTE` para converter o decode fused em staging.

### 2. O staging atual não reduz o conjunto de pesos host

- O buffer `stage_` é uma alocação `sycl::malloc_device` limitada e guarda especialistas copiados para VRAM.
- Porém, a origem dessas cópias é `L.gate_exps.p`, `L.up_exps.p`, `L.down_exps.p`, que são os buffers host pinned criados no loader.
- Assim, o staging resolve o acesso eficiente ao especialista selecionado, mas não resolve o consumo de RAM causado pela alocação integral de todos os especialistas.
- O loader cria cada tensor especialista inteiro com `sycl::malloc_host`, e o Engine constrói ponteiros por especialista dentro desses buffers.

### 3. O caminho fused possui sobreposição de cópia e cálculo

- `k_ftopk2`/ `topk_body` seleciona especialistas e aponta para cache ou host.
- `k_fgu5` pode copiar gate/up para o slot admitido enquanto executa o cálculo de gate/up.
- O kernel também agenda cópias de down para especialistas recém-admitidos.
- `k_fill` realiza cópias de especialistas do host pinned para slots de cache.
- A arquitetura atual combina zero-copy de misses e cache de especialistas quentes; o modo CPU, quando disponível, é uma terceira estratégia e não é suportado para os formatos Q2 atuais.
- Uma alteração de backing store precisa manter a semântica e o lifetime das fontes até que todos os kernels/cópias tenham terminado. O staging não pode ser reutilizado enquanto um comando assíncrono ainda lê seus bytes.

### 4. Nova pista técnica: Level Zero External Memory Mapping

Documentação oficial consultada: Level Zero Specification 1.22.20, extensão External Memory Mapping, introduzida no Level Zero 1.14:
https://oneapi-src.github.io/level-zero-spec/level-zero/1.22.20/core/EXT_ExternalMemMap.html

A extensão descreve um mecanismo promissor:

- `ze_external_memmap_sysmem_ext_desc_t` pode ser passado no `pNext` de `ze_host_mem_alloc_desc_t` para mapear memória de sistema existente como uma alocação host acessível ao dispositivo, usando `zeMemAllocHost`.
- O ponteiro e o tamanho precisam estar alinhados à página do sistema operacional.
- Em caso de sucesso, o ponteiro retornado é idêntico ao ponteiro original; o endereço virtual é preservado.
- Para memória read-only, a documentação exige `ZE_HOST_MEM_ALLOC_FLAG_MEM_READ_ONLY`.
- A memória original precisa permanecer válida durante toda a vida da importação.
- Intervalos mapeados não podem se sobrepor; `zeMemFree` remove o mapeamento nas tabelas de página do dispositivo, mas não libera a memória original.
- **Limitação crítica:** a especificação diz que heap/stack/armazenamento estático são suportados; memória obtida por outros meios é dependente de plataforma e driver, sem garantia. Portanto, não está garantido que um `mmap` de arquivo seja importável no driver Intel usado pelo usuário.

Isso oferece uma possível ponte entre mmap e acesso de kernel direto, mas ainda não prova que o arquivo mapeado do GGUF pode ser importado na Arc B580. O caminho precisa ser testado com o driver/runtime reais.

### 5. Distinção entre importação para kernel e preparação para cópia

A documentação Intel oneAPI sobre otimização de transferências descreve `sycl::prepare_for_device_copy` e `sycl::release_from_device_copy` para preparar/liberar memória de sistema usada por APIs de cópia.

Isso pode ser útil para transferir páginas do mmap para um buffer device/pinned, mas **não é evidência de que o ponteiro preparado possa ser dereferenciado diretamente por kernels**. O objetivo do projeto exige distinguir:
- importação/registro para acesso remoto por kernels; e
- preparação de uma origem host para operações explícitas de cópia.

Não tratar essas APIs como equivalentes.

### 6. Próximo experimento mínimo (ainda não executado)

Antes de alterar o loader Qwen4 ou o formato GGUF, criar um teste isolado de memória que:
1. Crie um arquivo temporário com dados determinísticos.
2. Faça `mmap(PROT_READ)` de uma região alinhada a páginas.
3. Tente importá-la via `zeMemAllocHost` + `ze_external_memmap_sysmem_ext_desc_t` + flag read-only.
4. Consulte `zeMemGetAllocProperties` e confirme `ZE_MEMORY_TYPE_HOST_IMPORTED`.
5. Execute um kernel SYCL que leia amostras e reduza/checksum os dados.
6. Compare o checksum com a CPU.
7. Desfaça a importação com `zeMemFree` antes de `munmap`.
8. Registre erros, alinhamento, memória residente/pinned e throughput de leitura GPU.

O teste deve falhar de forma limpa quando a extensão não estiver disponível ou o driver rejeitar o mmap. Não deve tocar no loader principal nem nos arquivos do modelo.

Se a importação funcionar, o próximo passo é medir se a leitura remota por kernel mantém desempenho suficiente e se o driver fixa/reserva fisicamente toda a região importada ou apenas estabelece mapeamentos. A especificação garante o mapeamento, mas não garante a política de residência/consumo de RAM que o projeto precisa.

### 7. Fontes externas consultadas

- Level Zero Specification 1.22.20 — External Memory Mapping Extension: https://oneapi-src.github.io/level-zero-spec/level-zero/1.22.20/core/EXT_ExternalMemMap.html
- Intel oneAPI GPU Optimization Guide 2025-0 — Optimizing Data Transfers: https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-0/optimizing-data-transfers.html
- Intel oneAPI GPU Optimization Guide 2025-2 — Unified Shared Memory Allocations: https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-2/unified-shared-memory-allocations.html

### 8. Avaliação atual da hipótese

A extensão Level Zero External Memory Mapping é a primeira pista concreta que pode permitir manter os especialistas em mmap e ainda apresentar ao dispositivo endereços importados. Ela é potencialmente mais conservadora que reescrever imediatamente os kernels para ler de buffers de staging.

Entretanto, o ponto decisivo permanece experimental: a documentação não garante importação de memória mmap em qualquer driver. Mesmo que a importação funcione, ainda é preciso medir o custo de page faults, residência de páginas, pinned memory real e desempenho de leituras aleatórias/coalescidas. Não considerar a hipótese validada até passar pelo teste mínimo na Arc B580.


## Atualização da investigação — integração SYCL/Level Zero e validação da extensão (2026-12-09)

Pesquisa complementar em documentação oficial Intel/Level Zero. Nenhuma implementação foi feita.

### 1. O ArcAngel pode obter os handles nativos sem abandonar SYCL

A documentação Intel oneAPI 2026-0 para o backend Level Zero descreve:
- Inclusão de `level_zero/ze_api.h` seguida de `sycl/ext/oneapi/backend/level_zero.hpp`.
- `sycl::get_native<sycl::backend::ext_oneapi_level_zero>(obj)` para obter handles Level Zero dos objetos SYCL suportados, incluindo platform, device, context, queue e event.
- O handle nativo de contexto pode ser usado nas chamadas Level Zero, desde que respeitadas as regras de ownership/lifetime e sincronização do backend.

Fonte: https://www.intel.com/content/www/us/en/docs/dpcpp-cpp-compiler/developer-guide-reference/2026-0/intel-oneapi-level-zero-backend-specification.html

**Implicação:** em princípio, o teste de External Memory Mapping pode ser escrito como um pequeno módulo de interoperabilidade dentro do projeto SYCL existente, sem reescrever filas/kernels em Level Zero. A obtenção do handle não transfere ownership do objeto SYCL. O código precisa manter o contexto SYCL vivo e seguir as regras de uso concorrente dos handles nativos.

### 2. Verificação da extensão no driver

A API Level Zero oferece `zeDriverGetExtensionProperties` para enumerar as extensões expostas pelo driver.

Antes de chamar a extensão, o teste deve:
1. Obter o driver associado ao platform SYCL via `get_native(platform)`.
2. Enumerar as extensões desse driver com `zeDriverGetExtensionProperties`.
3. Verificar a presença da extensão External Memory Mapping e sua versão suportada.
4. Somente então preparar o descritor `ze_external_memmap_sysmem_ext_desc_t` e chamar `zeMemAllocHost`.

A extensão foi introduzida no Level Zero 1.14, mas isso não significa que toda versão de runtime/driver instalada a exponha. A presença deve ser consultada em runtime; não inferir suporte apenas pelo header instalado ou pela versão do oneAPI.

Fonte: https://oneapi-src.github.io/level-zero-spec/level-zero/1.22.20/core/api/apis/driver.html

### 3. Importação do mmap: requisitos e cuidados

Segundo a especificação:
- O intervalo importado precisa ter início e tamanho alinhados ao tamanho de página do sistema.
- O descritor é encadeado no `pNext` de `ze_host_mem_alloc_desc_t`.
- A memória do arquivo é read-only; o descritor de alocação deve incluir `ZE_HOST_MEM_ALLOC_FLAG_MEM_READ_ONLY`.
- Após sucesso, o endereço retornado deve ser o mesmo do mmap.
- `zeMemGetAllocProperties` deve indicar `ZE_MEMORY_TYPE_HOST_IMPORTED`.
- O intervalo mmap original deve permanecer válido até depois de `zeMemFree`.
- Não criar imports sobrepostos.
- A documentação não garante suporte a mmap; o driver pode rejeitar com `ZE_RESULT_ERROR_INVALID_ARGUMENT`.

### 4. Atenção ao custo real de memória

Mesmo se a importação for aceita, isso não prova que o objetivo de RAM foi alcançado:
- O driver pode precisar fixar/reservar páginas para permitir acesso do dispositivo.
- A extensão cria mapeamentos de página para o dispositivo, mas a especificação consultada não promete que as páginas permaneçam não residentes ou não pinned.
- O kernel pode causar page faults e leituras de páginas do arquivo sob demanda, mas a política efetiva de residência deve ser medida.
- Importar o shard inteiro pode produzir um consumo de RAM/pinned muito maior que importar apenas janelas de especialistas. O teste inicial deve usar uma região pequena e, depois, regiões por tensor ou janela, nunca importar dezenas de GB sem medir.

**Não confundir** endereço virtual preservado com residência física sob demanda: são propriedades distintas.

### 5. Protocolo de teste atualizado

O primeiro protótipo deve ser um executável isolado, sem tocar no loader Qwen4:
1. Inicializar SYCL e confirmar que o backend selecionado é Level Zero.
2. Obter driver/context/device nativos.
3. Enumerar e confirmar a extensão External Memory Mapping.
4. Criar arquivo de teste e fazer mmap read-only de região page-aligned.
5. Importar a região via `zeMemAllocHost` e o descritor da extensão, usando a flag read-only.
6. Verificar ponteiro idêntico e `ZE_MEMORY_TYPE_HOST_IMPORTED`.
7. Submeter kernel SYCL de checksum sobre posições distribuídas da região.
8. Comparar checksum GPU/CPU.
9. Medir latência, throughput e crescimento de RSS/PSS/pinned (na medida em que o driver/OS expuser métricas úteis).
10. Chamar `zeMemFree` para remover o mapeamento do dispositivo.
11. Somente depois executar `munmap` e fechar o arquivo.

O teste precisa contemplar:
- extensão ausente;
- extensão presente, mas mmap recusado;
- importação bem-sucedida;
- leitura de páginas frias e quentes;
- regiões pequenas e crescentes;
- cleanup após erro parcial.

### 6. Hipótese de arquitetura refinada

Há agora duas opções que devem ser comparadas experimentalmente:

**A. Importação direta mmap → Level Zero host-imported**
- Mantém o endereço original e pode permitir que os kernels fused leiam os dados sem copiar para um buffer pinned separado.
- Menor alteração potencial no contrato de ponteiros de `DCache`/kernels.
- Riscos: suporte do driver ao mmap, custo de importação, page faults, residência/pinning e lifetime rigoroso.

**B. mmap → staging pinned limitado → cache GPU**
- Usa o arquivo como backing store e copia apenas especialistas necessários para um buffer pinned pequeno, depois para a cache GPU.
- Mais previsível em termos de acesso SYCL, mas exige adaptar os caminhos de cópia/execução e sincronização para não serializar o decode.
- Evita depender da importação direta de mmap, mas pode acrescentar cópias e CPU overhead.

A opção A merece um teste mínimo antes de projetar mudanças grandes na B. Se falhar ou tiver custo de memória inaceitável, B continua como fallback arquitetural. Nenhuma das duas está validada.

### 7. Referências externas adicionais

- Intel oneAPI Level Zero Backend Specification 2026-0: https://www.intel.com/content/www/us/en/docs/dpcpp-cpp-compiler/developer-guide-reference/2026-0/intel-oneapi-level-zero-backend-specification.html
- Level Zero Driver API — `zeDriverGetExtensionProperties`: https://oneapi-src.github.io/level-zero-spec/level-zero/1.22.20/core/api/apis/driver.html
- Level Zero External Memory Mapping Extension: https://oneapi-src.github.io/level-zero-spec/level-zero/1.22.20/core/EXT_ExternalMemMap.html


## Atualização da investigação — semântica type/ktype e alinhamento de imports (2026-12-09)

### 1. O código já separa tipo GGUF original de layout consumido pelo kernel

Inspeção adicional de `src/qwen4.cpp`, `src/qwen4.h`, `src/gguf_file.cpp` e `src/quant.h`:

- `Wt::type` representa o tipo original declarado no GGUF.
- `Wt::ktype` representa o layout efetivamente lido pelos kernels. Pode ser igual ao tipo original ou um layout interno repacked.
- No loader atual, após repack, `w.type` permanece igual a `t.type`, enquanto `w.ktype` recebe IDs internos como `IQ3_XXSR`, `IQ3_SR`, `IQ4_XSR`, `Q4_KE`, `Q5_KE` ou `Q6_KE`.
- `Wt` também guarda `p`, `aux`, `aux2`, `row_bytes`, `arb` e `arb2`, que descrevem a disposição em planos usada pelos kernels.
- O parser `type_info()` em `gguf_file.cpp` só conhece tipos GGUF padrão e calcula `n_bytes` a partir deles.
- `shape()` em `quant.h` conhece alguns IDs internos para uso em kernels, mas isso não faz com que o parser GGUF os aceite.

**Consequência para o writer custom:** não é obrigatório sobrescrever `Wt::type` para usar um layout interno. É possível preservar o tipo original no cabeçalho GGUF e armazenar metadados privados que informem ao loader que o payload foi repacked e qual `ktype`/layout deve ser usado. Porém, isso faz um leitor GGUF genérico interpretar bytes repacked como se fossem o formato original, produzindo dados incorretos sem necessariamente rejeitar o arquivo. Usar IDs privados explícitos faria leitores genéricos rejeitarem o tipo desconhecido, o que é mais seguro contra leitura silenciosamente errada, mas exige estender o parser `type_info()` e documentar a extensão.

A decisão ainda não está tomada. A segurança contra leitores genéricos e a compatibilidade com ferramentas GGUF devem ser tratadas como requisito do formato.

### 2. Alinhamento de página complica imports por especialista

A extensão External Memory Mapping exige que o endereço inicial e o tamanho importados sejam alinhados à página do sistema.

- Os offsets dos tensores GGUF são alinhados pelo valor `general.alignment` (normalmente 32 bytes), não necessariamente a 4096 bytes.
- O início de cada especialista também pode cair dentro de uma página compartilhada com dados adjacentes.
- Arredondar cada especialista individualmente para limites de página pode fazer regiões adjacentes se sobreporem.
- A especificação proíbe intervalos de importação sobrepostos; além disso, liberar uma importação que compartilha páginas de outra pode invalidar o mapeamento de dispositivo da região sobreposta.
- Logo, uma implementação de importação por especialista precisa de um alocador/gerenciador de intervalos por página, ou precisa importar janelas maiores não sobrepostas. Não basta arredondar cada ponteiro independentemente.

Essa questão não invalida a extensão, mas pode reduzir a simplicidade de imports pequenos e frequentes. O protótipo inicial deve testar uma única região alinhada e independente; a estratégia de granularidade só deve ser desenhada após o resultado.

### 3. Novo item de validação do formato custom

Antes de converter o modelo inteiro, fazer um GGUF sintético com:
- poucos tensores pequenos;
- tipo original e metadado de layout custom;
- teste de leitura pelo parser ArcAngel;
- verificação de tamanho/offset e checksum dos bytes;
- teste negativo garantindo que uma versão incompatível do loader rejeite o formato, em vez de interpretá-lo silenciosamente como o layout original.

O formato precisa carregar versão de layout explícita. Um payload repacked nunca deve depender apenas de uma convenção implícita compartilhada entre conversor e runtime.


## Atualização da investigação — contrato de shards e inicialização do cache (2026-12-09)

### 1. O loader impõe atualmente um contrato rígido de dois shards

Inspeção de `Model::Model` em `src/qwen4.cpp`:

- O argumento `path` precisa conter exatamente o padrão `-00001-of-00002.gguf`; caso contrário, o loader lança erro.
- O segundo shard é derivado substituindo esse trecho por `-00002-of-00002.gguf`.
- O primeiro shard precisa declarar `general.architecture = qwen4exp` e contém os metadados de arquitetura usados para dimensionar o modelo.
- O segundo shard é aberto como `f1_` e precisa conter `per_layer_token_embd.weight`; o ponteiro PLE aponta diretamente para o mmap desse segundo arquivo.
- Ambos os `GgufFile` são membros `unique_ptr` de `Model`, então os mapeamentos permanecem vivos até a destruição do Model.
- Não há, no caminho inspecionado, descoberta genérica de shards por metadata; o segundo nome é construído por substituição literal.

**Consequência:** qualquer formato customizado deve decidir explicitamente se:
1. preserva os dois nomes e o segundo shard PLE original; ou
2. altera o contrato do loader para localizar um novo arquivo principal customizado mantendo o shard PLE intacto.

A primeira alternativa tende a reduzir o escopo inicial e evita reempacotar a PLE. Um arquivo principal customizado com nome novo exigirá adaptar a validação/derivação do nome do segundo shard.

### 2. O cache é preenchido imediatamente na criação do Engine

- O Engine calcula tamanhos por especialista usando `row_bytes` dos tensores gate/up/down.
- Cria o cache GPU por camada.
- Em seguida, chama `load_slot(il, sl, sl)` para preencher cada slot inicial com o especialista de mesmo índice.
- `load_slot` faz três cópias assíncronas explícitas da origem host para o slot device: gate, up e down.
- Só depois o Engine espera a fila e termina a inicialização.
- A tabela `hptr_dev_` é construída com ponteiros base por especialista para os três tensores, e enviada para memória device.

**Consequência:** um modo mmap-importado precisa também considerar o preenchimento inicial do cache. Não basta alterar os ponteiros usados no cache miss durante decode: `load_slot`, `refresh_cache`, staging de prefill e os testes de cópia também consomem `L.*_exps.p`.

### 3. Implicação para `GgufFile::release`

O loader atual chama `release()` depois de copiar cada tensor para a alocação pinned/device. Isso é coerente com a arquitetura de cópia atual.

Se os especialistas permanecerem como origem mmap importada para o dispositivo:
- não se pode aplicar `MADV_DONTNEED`/ `POSIX_FADV_DONTNEED` indiscriminadamente às páginas que ainda serão lidas pelos kernels;
- a importação precisa ser liberada com `zeMemFree` antes do `munmap` original;
- o lifetime do mmap/import precisa abranger todos os usos assíncronos por `q_`, `cq_`, `cq2_` e filas de cópia;
- o loader não pode continuar a tratar o tensor como se já tivesse sido copiado e estivesse seguro para descarte.

Essa é uma alteração de ownership/lifetime, não apenas uma troca de ponteiro.


## Atualização da investigação — caminhos de referência, prompt e cópia de especialistas (2026-12-09)

Inspeção adicional de `src/qwen4.cpp`, `src/qwen4.h`, `src/gguf_file.cpp` e `src/kernels.h`. Nenhum arquivo-fonte foi alterado.

### 1. `Q4_FAST=0` não elimina a dependência de especialistas pinned

O caminho de referência chega a `Engine::moe()`, que chama `route_small(il, 1, ...)`. Para até 16 tokens, `moe_b()` também pode usar `route_small()`.

No caminho padrão de `route_small()`:
- A tabela `hptr_dev_` contém ponteiros para gate/up/down de todos os especialistas.
- O kernel de roteamento escolhe entre o slot da cache GPU e os ponteiros host de `hptr_dev_`.
- Em cache miss, os kernels leem diretamente da memória host pinned.
- O comentário do código reporta aproximadamente 11 GB/s para leituras zero-copy coalescidas nos layouts repacked.

Com `Q4_HOST_ROUTE`, o host recebe os IDs, escolhe os especialistas e copia os misses para `stage_` via DMA antes dos kernels. Se o staging enche, o código pode voltar a apontar diretamente para a origem host; `Q4_ZC` também força a rota sem staging.

**Conclusão:** `Q4_FAST=0` é útil como caminho de referência para validar resultados e isolar problemas, mas não é um modo low-RAM pronto. Tanto o zero-copy quanto o staging continuam usando `L.gate_exps.p`, `L.up_exps.p` e `L.down_exps.p` como origem; atualmente esses ponteiros apontam para os grandes buffers pinned criados no loader.

### 2. O prefill/batched path também lê diretamente dos buffers de especialistas

Em `moe_b()`, para batches maiores que 16 (ou quando `Q4_HOST_ROUTE` muda o fluxo), o código:
- agrupa pares token/especialista no host;
- usa slots da cache quando disponíveis;
- usa a área de prompt staging `bstage_` quando há espaço e o prefetch não está ativo;
- caso contrário, usa os ponteiros diretos `L.*_exps.p`;
- copia os ponteiros resultantes para a tabela device usada pelos kernels.

O prefetch de prompt também agenda cópias dos mesmos ponteiros para buffers de staging. Logo, um backing store mmap precisa atender não apenas o decode fused, mas também o prefill, o prefetch e o fallback de zero-copy. Um experimento que valide somente `route_small()` ainda não valida o runtime inteiro.

### 3. A tabela de ponteiros é uma interface central de compatibilidade

A tabela `hptr_dev_` é construída uma vez para todos os especialistas, com três ponteiros por especialista (gate, up, down), e passada aos caminhos de roteamento/cache. A implementação fused usa `DCache` com essa mesma tabela; `k_fill` e as rotinas de admissão fazem as cópias para a cache.

Isso confirma uma possível fronteira de abstração para uma futura implementação:
- preservar os endereços/pointers consumidos pelos kernels, se a importação Level Zero funcionar; ou
- substituir a origem de cada cópia por um provedor que leia do mmap para staging pinned limitado, sem exigir que os kernels conheçam o formato do arquivo.

Ainda não se deve escolher entre as duas. A segunda opção precisará lidar com cópias assíncronas e garantir que cada buffer de staging não seja sobrescrito antes de todos os comandos que o consomem terminarem.

### 4. Verificação de cache depende da origem original

`Engine::check_cache()` compara os bytes dos slots GPU diretamente com `L.*_exps.p`. Isso é uma boa ferramenta de validação para um backing store alternativo, desde que a origem permaneça acessível. Se a arquitetura passar a reutilizar staging temporário, o teste precisa comparar o conteúdo do slot com a região correta do arquivo (ou com checksum previamente calculado), e não com um buffer que já tenha sido reutilizado.

### 5. Estado de memória do parser GGUF

O parser atual:
- faz `mmap(PROT_READ, MAP_PRIVATE)` do arquivo inteiro;
- calcula offsets dos tensores a partir do cabeçalho e de `general.alignment` (padrão 32);
- define `GgufTensor::data` como ponteiro direto para dentro do mmap;
- calcula `n_bytes` usando a tabela de tipos GGUF padrão;
- `release(p,n)` aplica `madvise(MADV_DONTNEED)` e `posix_fadvise(POSIX_FADV_DONTNEED)` somente às páginas inteiras internas ao intervalo, usando atualmente 4096 como tamanho de página.

O parser não possui writer nem abstração de backing store. A rotina `release()` assume que o tensor já foi copiado e não será mais necessário na origem. Um novo modo que mantém os especialistas no mmap terá de tornar essa política explícita (por exemplo, não chamar `release` nesses tensores e controlar separadamente import/lifetime), em vez de apenas reaproveitar a rotina atual.

### 6. Implicação para a ordem dos próximos experimentos

A ordem de menor risco continua sendo:

1. Testar a extensão External Memory Mapping isoladamente com uma região mmap pequena e alinhada.
2. Se funcionar, testar crescimento da região e medir RSS/PSS, comportamento frio/quente e throughput; não assumir que o sucesso de um bloco pequeno prova viabilidade para dezenas de GB.
3. Somente depois testar acesso de kernel a um especialista real, sem modificar o loader principal.
4. Em paralelo, desenhar o staging limitado como fallback, incluindo slots, eventos e regras de reutilização.
5. Validar separadamente decode fused, caminho de referência e prefill antes de chamar o modo de utilizável.

O objetivo continua sendo executar Qwen4-35B-A3B UD-Q2_K_XL com o orçamento combinado de aproximadamente 11–11,5 GB de VRAM e 10 GB de RAM disponível. Nenhuma medição real de mmap import foi feita ainda.


## Atualização da investigação — implementação Intel da External Memory Mapping (2026-12-09)

Pesquisa no repositório oficial `intel/compute-runtime`. Esta descoberta torna a hipótese mais concreta, mas ainda não valida a versão instalada na máquina do usuário. Nenhum código do ArcAngel foi alterado.

### 1. Documento experimental da Intel menciona explicitamente mmap e acesso direto por kernel

Arquivo oficial:
https://github.com/intel/compute-runtime/blob/master/level_zero/doc/experimental_extensions/EXTERNAL_MEMMAP_SYSMEM.md

O documento descreve `ze_external_memmap_sysmem` como uma forma de mapear uma alocação de host já existente — cita `malloc`, `aligned_alloc`, `mmap` e buffers de frameworks — para uma alocação USM host, sem cópia. Ele afirma que o ponteiro USM resultante referencia as mesmas páginas físicas e é diretamente acessível pela CPU e GPU.

O exemplo documentado:
- consulta `zeDriverGetExtensionProperties` pelo nome `ZE_EXTERNAL_MEMORY_MAPPING_EXT_NAME`;
- monta `ze_external_memmap_sysmem_ext_desc_t` em `pNext` de `ze_host_mem_alloc_desc_t`;
- chama `zeMemAllocHost`;
- passa o ponteiro resultante diretamente como argumento de kernel;
- libera a importação com `zeMemFree` antes de liberar a alocação original.

O próprio documento lista limitações:
- endereço e tamanho precisam estar alinhados a um page size suportado pelo dispositivo;
- a memória precisa estar committed e ser mapeável pelo driver;
- a aplicação continua responsável pelo backing store e pelo lifetime;
- o descritor só vale para `zeMemAllocHost`, não para `zeMemAllocDevice` nem `zeMemAllocShared`.

**Importante:** o arquivo está na seção `experimental_extensions` do repositório do Compute Runtime. É evidência da implementação/documentação Intel, não garantia de que toda versão distribuída do driver tenha o recurso habilitado.

### 2. O código-fonte atual do Compute Runtime contém um caminho específico para esse descritor

Arquivo:
https://github.com/intel/compute-runtime/blob/master/level_zero/core/source/context/context.cpp

Em `Context::allocHostMem`, quando `lookupTable.isExternalMemmapSystem`:
- valida alinhamento em uma condição específica de import não alinhado;
- chama `MemoryManager::isHostMemoryMappable(pointer, size, writable)`;
- configura o endereço original como `hostptr`;
- marca a alocação como `isExternalMemmapAllocation`;
- cria a alocação USM via `svmAllocsManager->createUnifiedMemoryAllocation`;
- retorna o mesmo endereço lógico ou falha com `ZE_RESULT_ERROR_INVALID_ARGUMENT`.

O parser do descritor fica em:
https://github.com/intel/compute-runtime/blob/master/level_zero/core/source/helpers/properties_parser.h

Isso confirma que não é apenas uma estrutura declarada nos headers: há um ramo real de tratamento no código do runtime. A aceitação concreta do intervalo ainda depende de `isHostMemoryMappable`, do driver e do dispositivo.

### 3. Como interpretar a documentação genérica versus a documentação Intel

A especificação Level Zero genérica diz que heap/stack/global são suportados e que outros tipos de memória, incluindo mmap, dependem de plataforma/driver e não são garantidos:
https://oneapi-src.github.io/level-zero-spec/level-zero/1.22.20/core/EXT_ExternalMemMap.html

O documento experimental do Intel Compute Runtime inclui mmap explicitamente entre as origens suportadas. Não há contradição necessária: a especificação deixa a garantia aberta para o driver; o runtime Intel documenta uma implementação que pretende aceitar esse tipo de backing, sujeita à validação interna de mapeabilidade.

### 4. Consequência para o experimento ArcAngel

A hipótese A (mmap GGUF → Level Zero imported host USM → kernel) merece continuar como primeiro experimento. O teste mínimo deve ser ajustado para:
1. consultar o nome de extensão exato `ZE_EXTERNAL_MEMORY_MAPPING_EXT_NAME`;
2. verificar a versão reportada pelo driver;
3. testar primeiro uma região criada por `mmap(PROT_READ)`, read-only, page-aligned;
4. chamar `zeMemAllocHost` e registrar o retorno e `zeMemGetAllocProperties`;
5. executar kernel de checksum lendo o ponteiro importado;
6. verificar cleanup `zeMemFree` antes de `munmap`;
7. medir RSS/PSS e comportamento de páginas frias/quentes.

A checagem de `isHostMemoryMappable` é um gate decisivo: mesmo com a extensão anunciada, um intervalo específico pode ser recusado. Não assumir que a B580 ou a versão Mesa/Level Zero local aceita o arquivo mmap apenas porque o código atual do repositório Intel implementa o descritor.

### 5. Estado da hipótese após a pesquisa

- **Documentado pelo runtime Intel:** mmap é uma origem prevista pela extensão experimental.
- **Confirmado no código-fonte do runtime:** existe ramo de alocação que valida mapeabilidade e cria USM host importado.
- **Ainda desconhecido:** se a versão de Level Zero/Compute Runtime instalada na B580 anuncia a extensão, aceita um mmap read-only de arquivo GGUF e mantém consumo de RAM dentro do orçamento.
- **Ainda desconhecido:** se a importação de uma região grande preserva a residência sob demanda ou causa pressão/pinning incompatível com os ~10 GB de RAM disponíveis.

Não rebaixar o staging limitado como fallback até que o teste real seja aprovado.


## Atualização da investigação — Xe userptr, pinning e fault mode (2026-12-09)

Inspeção do caminho Linux/Xe no Intel Compute Runtime e do código do kernel Linux Xe. Esta seção refina a conclusão anterior: o caminho MAP_USERPTR não implica necessariamente pin permanente de toda a região; o comportamento depende do modo da VM. Nenhum fonte do ArcAngel foi alterado.

### 1. Caminho de importação no runtime Intel (Linux)

Arquivos oficiais:
- `shared/source/memory_manager/unified_memory_manager.cpp`
- `shared/source/memory_manager/memory_manager.cpp`
- `shared/source/os_interface/linux/drm_memory_manager.cpp`
- `shared/source/os_interface/linux/xe/ioctl_helper_xe.cpp`

Fluxo observado:
1. External Memory Mapping define o endereço original como `hostptr` e marca `isExternalMemmapAllocation`.
2. `SVMAllocsManager::createUnifiedMemoryAllocation()` reconhece o ponteiro externo e chama `allocateGraphicsMemoryWithProperties(..., externalPtr)`.
3. `MemoryManager::createMultiGraphicsAllocationInSystemMemoryPool()` usa `createGraphicsAllocationFromExistingStorage()` com `allocateMemory=false`.
4. O caminho Linux cria GraphicsAllocation sobre o endereço fornecido; o gerenciador de host pointer prepara fragmentos e objetos de buffer.
5. `DrmMemoryManager::allocUserptr()` registra o endereço no helper Xe.
6. O helper Xe associa o endereço ao GPU VA no bind e emite `DRM_XE_VM_BIND_OP_MAP_USERPTR`.

No Xe helper atual, `DrmIoctl::gemUserptr` não cria um GEM object real por ioctl: chama `updateBindInfo(userPtr)` e guarda o endereço. Mais tarde `xeVmBind()` reconhece esse endereço e transforma a operação em `MAP_USERPTR`, com `obj=0` e o endereço de usuário no campo `obj_offset/userptr`.

Links:
- https://github.com/intel/compute-runtime/blob/master/shared/source/memory_manager/unified_memory_manager.cpp
- https://github.com/intel/compute-runtime/blob/master/shared/source/memory_manager/memory_manager.cpp
- https://github.com/intel/compute-runtime/blob/master/shared/source/os_interface/linux/drm_memory_manager.cpp
- https://github.com/intel/compute-runtime/blob/master/shared/source/os_interface/linux/xe/ioctl_helper_xe.cpp

### 2. A distinção decisiva: VM normal versus fault mode

No kernel Linux Xe, `xe_vma_userptr_pin_pages()`:
- calcula `num_pages` com base no tamanho completo da VMA userptr;
- chama `get_user_pages_fast()` para obter as páginas do intervalo;
- constrói scatter-gather table e faz `dma_map_sgtable()`;
- libera as referências temporárias de página após montar o mapeamento DMA.

O código também usa MMU interval notifier para detectar invalidação e repin. Portanto, não é correto descrever isso simplesmente como pin permanente: as páginas não são mantidas como pin permanente pela VMA após esse caminho; a validade do mapeamento é acompanhada e refeita quando necessário.

**Mas** em VM sem fault mode, o pin/repin abrange o intervalo inteiro da VMA userptr, e isso pode trazer páginas do arquivo inteiro para o caminho DMA de uma vez. Isso é incompatível com a suposição de que um único import de 12,8 GB automaticamente mantém somente os especialistas usados em RAM.

No modo fault mode, o kernel Xe trata page faults recuperáveis. O documento da arquitetura Xe afirma que o driver usa recoverable page faults para isso. Esse modo pode permitir que o mapeamento seja materializado por demanda, mas precisa ser validado para userptr/mmap e para a versão real do kernel.

Fontes:
- Kernel Xe `xe_vm.c`: https://code.googlesource.com/linux/torvalds/linux/+/586b5dfb51b962c1b6c06495715e4c4f76a7fc5a/drivers/gpu/drm/xe/xe_vm.c
- Kernel Xe VM documentation: https://code.googlesource.com/linux/torvalds/linux/+/586b5dfb51b962c1b6c06495715e4c4f76a7fc5a/drivers/gpu/drm/xe/xe_vm_doc.h
- DRM Xe UAPI: https://www.kernel.org/doc/html/latest/gpu/driver-uapi.html

### 3. O runtime Intel tenta habilitar fault mode automaticamente quando suportado

No runtime:
- `IoctlHelperXe::isPageFaultSupported()` testa a criação de VM com `DRM_XE_VM_CREATE_FLAG_LR_MODE | DRM_XE_VM_CREATE_FLAG_FAULT_MODE`.
- `Drm::createDrmVm()` calcula `enablePageFault = hasPageFaultSupport() && useVmBind`.
- `getFlagsForVmCreate()` inclui `DRM_XE_VM_CREATE_FLAG_FAULT_MODE` quando `enablePageFault` é verdadeiro (ou quando debugging está ativo).

Logo, o comportamento no sistema do usuário depende de o runtime instalado detectar suporte ao flag e criar a VM com fault mode. Não basta saber que o kernel é 7.0 ou que o driver é `xe`.

Links:
- https://github.com/intel/compute-runtime/blob/master/shared/source/os_interface/linux/drm_neo.cpp
- https://github.com/intel/compute-runtime/blob/master/shared/source/os_interface/linux/xe/ioctl_helper_xe.cpp

### 4. Consequência de arquitetura para ArcAngel

Atualização da hipótese A:
- **Importar o arquivo inteiro uma vez:** simples para os ponteiros dos kernels, mas potencialmente perigoso se a VM não estiver em fault mode; pode solicitar páginas de todo o intervalo userptr.
- **Importar regiões menores e não sobrepostas:** permite limitar o intervalo associado a cada mapeamento, mas exige gerenciador de regiões alinhadas a página, sincronização de bind/unbind e garantia de que nenhum kernel ainda use o intervalo removido.
- **Fault mode:** é a alternativa mais interessante para preservar o modelo de ponteiro direto e explorar residência por demanda, desde que esteja realmente habilitado e que userptr de arquivo mmap seja suportado no sistema.
- **Staging limitado:** continua sendo fallback mais explícito e previsível, sem depender de page faults de GPU para ler o arquivo.

O modo fault pode eliminar a necessidade de mapear todos os especialistas de uma vez, mas ainda não prova que a memória fique dentro do orçamento de 10 GB. A página de arquivo acessada pode permanecer no page cache; a GPU pode disparar muitos faults; e a política de reclaim/repin pode afetar latência.

### 5. Próximo teste necessário no sistema real

Antes de qualquer integração no loader:
1. Identificar a versão real de `libze_loader`, Level Zero runtime e Intel Compute Runtime carregados pelo processo.
2. Confirmar a extensão `ZE_extension_external_memmap_sysmem` e sua versão.
3. Confirmar se o VM criado está com `DRM_XE_VM_CREATE_FLAG_FAULT_MODE` habilitado (log do runtime ou instrumentação mínima).
4. Fazer teste com mmap read-only pequeno, depois aumentar gradualmente.
5. Medir RSS/PSS, `/proc/<pid>/smaps`, page faults, MemAvailable e latência fria/quente.
6. Testar o mesmo intervalo com fault mode ativo e inativo, se houver forma segura de selecionar ambos.
7. Só então avaliar uma região real de especialista.

**Conclusão provisória:** o caminho Level Zero External Memory Mapping + Xe MAP_USERPTR é tecnicamente coerente com o objetivo, mas a propriedade de baixa RAM depende criticamente do fault mode e do comportamento real do kernel/runtime. Não se deve assumir que mmap import sozinho fornece cache sob demanda.


## Atualização da investigação — pin inicial de userptr também percorre a VMA inteira (2026-12-09)

Esta atualização corrige/refina a hipótese anterior de que habilitar fault mode no Xe poderia, por si só, tornar um único import grande de mmap automaticamente sob demanda. A inspeção do caminho de criação da VMA no kernel mostra uma etapa anterior ao primeiro page fault. Nenhum código-fonte do ArcAngel foi alterado.

### 1. Descoberta decisiva no caminho de criação da VMA

Arquivo oficial do kernel Linux Xe:
https://code.googlesource.com/linux/torvalds/linux/+/586b5dfb51b962c1b6c06495715e4c4f76a7fc5a/drivers/gpu/drm/xe/xe_vm.c

Em `xe_vm.c`:

- `xe_vma_create()` cria a VMA.
- Logo após a criação, o caminho de bind verifica `xe_vma_is_userptr(vma)`.
- Para userptr, chama `xe_vma_userptr_pin_pages()` imediatamente.
- Essa chamada não está condicionada a `!xe_vm_in_fault_mode(vm)` no trecho de criação.
- `xe_vma_userptr_pin_pages()` calcula `num_pages` usando o tamanho completo da VMA e percorre o intervalo com `get_user_pages_fast()`, depois monta SG e chama `dma_map_sgtable()`.

Portanto, **o primeiro registro/import de uma VMA userptr grande já pode tocar e mapear o intervalo inteiro antes de qualquer page fault de GPU**. Fault mode não deve ser tratado como prova de que a criação de um único import de 12,8 GB será lazy ou manterá apenas páginas dos especialistas acessados.

### 2. O que o page-fault handler realmente faz

Arquivo:
https://code.googlesource.com/linux/torvalds/linux/+/586b5dfb51b962c1b6c06495715e4c4f76a7fc5a/drivers/gpu/drm/xe/xe_gt_pagefault.c

- O handler localiza a VMA correspondente ao endereço que faultou.
- Se o userptr não foi invalidado desde o último pin, não chama novamente `xe_vma_userptr_pin_pages()`.
- Se houve invalidação/necessidade de repin, chama a função de pin, que trabalha sobre o tamanho completo daquela VMA.
- Depois realiza o bind/rebind da VMA para o GT que faultou.

Isso confirma que fault mode participa da resolução de mapeamentos GPU, mas não elimina o pin/registro inicial de todo o intervalo userptr. Também não se deve confundir a resolução de um page fault GPU com garantia de residência de RAM sob demanda para um arquivo mmap grande.

### 3. Precisão sobre “pinning”

A função obtém páginas com `get_user_pages_fast()`, cria a tabela scatter-gather e faz o mapeamento DMA; depois libera as referências temporárias obtidas em `pages[]`. Portanto, evitar a expressão simplista “pin permanente de toda a VMA”. A conclusão segura é: **o caminho inicial percorre o intervalo inteiro, obtém suas páginas e cria o mapeamento DMA para o intervalo completo**. O efeito exato sobre reclaim, RSS/PSS e pressão de RAM deve ser medido no sistema real.

### 4. Consequência para a arquitetura ArcAngel

A hipótese de importar o shard inteiro em uma única VMA perdeu força como solução low-RAM. Mesmo com fault mode, o primeiro import pode percorrer o intervalo completo.

Uma alternativa mais plausível a investigar é **importação em janelas menores e não sobrepostas**, por exemplo:
- mapear/importar somente uma janela que contenha os especialistas necessários;
- copiar os especialistas selecionados para o cache GPU existente;
- manter o import vivo até a conclusão das cópias/kernels que usam aquela janela;
- liberar o import com `zeMemFree` antes de liberar/alterar o mmap original;
- limitar o número e o tamanho das janelas ativas.

Isso pode limitar o intervalo percorrido por `get_user_pages_fast()` a cada import, mas ainda é apenas uma hipótese de arquitetura. O custo de criar/destruir imports, a granularidade, a reutilização de janelas, o número de VMAs e a sincronização com filas SYCL precisam ser medidos.

### 5. Restrição de alinhamento e layout

A especificação Level Zero exige ponteiro e tamanho alinhados à página do sistema operacional e proíbe intervalos importados sobrepostos:
https://oneapi-src.github.io/level-zero-spec/level-zero/1.22.20/core/EXT_ExternalMemMap.html

Como offsets de tensores GGUF normalmente seguem alinhamento menor (por exemplo, 32 bytes), uma janela de import não pode ser simplesmente o intervalo byte-a-byte de cada especialista. Será necessário:
- arredondar o início/fim para páginas;
- garantir que imports ativos não se sobreponham no espaço virtual;
- tratar especialistas adjacentes que compartilhem uma página;
- considerar janelas que agrupem vários especialistas;
- ou, em um formato customizado futuro, alinhar/pad os grupos de dados para facilitar imports independentes.

Não escolher ainda o layout customizado. Primeiro medir o custo e a viabilidade de uma janela pequena real.

### 6. Próxima sequência de validação

1. Confirmar que o driver carregado anuncia `ZE_extension_external_memmap_sysmem` (a enumeração ainda não foi executada).
2. Fazer import de um mmap read-only pequeno, alinhado à página, e validar leitura por kernel.
3. Repetir com janelas progressivamente maiores, medindo RSS/PSS, faults, MemAvailable e latência.
4. Comparar uma importação única maior com várias janelas pequenas, liberando cada janela corretamente.
5. Só então testar um bloco de dados equivalente a um especialista Q2 real.
6. Se a importação por janelas funcionar, desenhar integração opt-in com cache GPU; se não, manter staging pinned limitado como fallback.

**Conclusão revisada:** o fault mode continua relevante para o comportamento do VM, mas não resolve sozinho o problema de uma VMA userptr gigante. A estratégia a testar primeiro passa a ser importação granular em janelas page-aligned, não importação do shard inteiro.


## Atualização da investigação — custo estrutural e ciclo de vida das janelas importadas (2026-12-09)

Inspeção do código-fonte do Intel Compute Runtime, incluindo Context::allocHostMem, SVMAllocsManager, DrmMemoryManager e IoctlHelperXe. A pesquisa usa o código-fonte público do runtime Intel; a versão efetivamente instalada no sistema do usuário ainda precisa ser correlacionada ao mesmo código/commit. Nenhum código do ArcAngel foi alterado.

### 1. Cada importação cria uma alocação USM/GraphicsAllocation e um registro userptr

Fluxo verificado:
1. Context::allocHostMem() reconhece isExternalMemmapSystem.
2. Verifica MemoryManager::isHostMemoryMappable(pointer, size, writable).
3. Define o ponteiro externo como hostptr e marca isExternalMemmapAllocation.
4. Chama SVMAllocsManager::createUnifiedMemoryAllocation().
5. O caminho de alocação host externo cria uma GraphicsAllocation sobre o ponteiro fornecido, com allocateMemory=false para não criar uma cópia própria do backing store.
6. No Linux DRM, DrmMemoryManager::allocateUSMHostGraphicsMemory() chama allocUserptr(), que registra o endereço e tamanho por meio do helper DRM/Xe.
7. No caminho Xe, o bind correspondente usa DRM_XE_VM_BIND_OP_MAP_USERPTR com o endereço userptr.

Fontes: level_zero/core/source/context/context.cpp; shared/source/memory_manager/unified_memory_manager.cpp; shared/source/os_interface/linux/drm_memory_manager.cpp; shared/source/os_interface/linux/xe/ioctl_helper_xe.cpp.

Conclusão: a criação de cada janela não é apenas guardar um ponteiro em uma tabela. Ela cria objetos/alocações no runtime, registra um userptr e, quando vinculada à VM, estabelece um mapeamento Xe. Não foi encontrada evidência de que o runtime mantenha automaticamente um cache de imports externos para reutilização transparente entre chamadas zeMemAllocHost/zeMemFree.

### 2. O runtime possui um mecanismo interno de fragmentos, mas é experimental/debug

O código contém a flag EnableUsmHostPtrFragments:
- Default documentado no próprio código: -1 (disabled).
- Quando habilitada, permite respaldar alocações USM host com fragmentos de páginas compartilhados entre alocações.
- O comentário da flag diz explicitamente que imports desalinhados sobrepostos são rejeitados.
- Para External Memory Mapping desalinhado, Context::allocHostMem() só aceita esse caminho quando a flag está habilitada; nesse caso, imports read-only são rejeitados, alignment precisa ser zero e o tamanho solicitado precisa coincidir com o tamanho do descritor.
- O caminho de DrmMemoryManager mantém um registro de intervalos de imports apoiados por fragmentos e rejeita sobreposição desses intervalos.
- O código de liberação remove o registro de intervalo e limpa os fragmentos associados.

Fontes: shared/source/debug_settings/debug_variables_base.inl; level_zero/core/source/context/context.cpp; shared/source/os_interface/linux/drm_memory_manager.cpp; shared/source/memory_manager/memory_manager.cpp.

Implicação: não devemos depender dessa flag experimental para a primeira arquitetura. O caminho mais conservador é fornecer imports alinhados e não sobrepostos, sem ativar debug flags globais do runtime. O mecanismo de fragmentos é uma pista útil para entender o gerenciamento de páginas, não uma API estável de cache de janelas.

### 3. Granularidade de import e alinhamento

- A API External Memory Mapping exige endereço e tamanho alinhados ao page size do sistema.
- O SVMAllocsManager trata ponteiros externos usando MemoryConstants::pageSize; sem o modo de fragmentos, arredonda o tamanho da alocação para esse alinhamento.
- O DrmMemoryManager calcula o tamanho do userptr considerando getUserptrAlignment() e o offset do ponteiro. O teste unitário do runtime confirma que o alinhamento padrão retornado é MemoryConstants::allocationAlignment.
- Assim, não devemos assumir que qualquer janela de exatamente um tensor/especialista será uma unidade de mapeamento ideal. A janela precisa respeitar alinhamento de página e também ser testada contra as exigências de userptr/BO do runtime.

A política inicial deve usar janelas page-aligned e não sobrepostas, com tamanho fixo ou múltiplo do alinhamento efetivo confirmado no sistema. O tamanho final não deve ser escolhido por suposição: medir primeiro getpagesize() no Linux e validar o comportamento de import com tamanhos progressivos.

### 4. Custo de criação/liberação: o que está confirmado e o que não está

Confirmado no código:
- Cada import passa pelo caminho de criação de USM e GraphicsAllocation.
- Cada import Linux/Xe cria/gerencia userptr/BO e mapeamento de VM.
- zeMemFree chega ao mecanismo de liberação do SVM allocation; o runtime remove a alocação, libera os objetos GraphicsAllocation e limpa os recursos/fragmentos associados.
- A especificação exige que a aplicação não libere a memória original antes de zeMemFree.
- A especificação exige que o dispositivo não esteja mais referenciando a memória quando zeMemFree é chamado. A aplicação deve sincronizar as filas/kernels antes de liberar a janela.

Não confirmado:
- Latência real de zeMemAllocHost e zeMemFree na versão instalada.
- Se o custo domina o decode quando feito por token, por camada ou por lote.
- Se há otimizações internas do driver que amortizam alguma parte do bind/unbind.
- RSS/PSS e memória efetivamente residente durante imports pequenos e repetidos.

Não estimar números de overhead sem benchmark local.

### 5. Arquitetura refinada: janela persistente/reutilizável, não import por token

A investigação agora favorece um pool limitado de janelas importadas:
1. O backing mmap do arquivo customizado permanece aberto durante a vida do modelo.
2. Uma janela importada tem endereço/tamanho fixos, alinhados e não sobrepostos.
3. O pool mantém um número pequeno de janelas importadas ativas, em vez de criar um import a cada cache miss/token.
4. Uma janela só pode ser liberada/reutilizada depois que todas as filas/eventos que usam seu endereço tiverem concluído.
5. Os especialistas necessários são copiados para o cache GPU existente; a janela pode então ser reciclada quando não houver comandos pendentes.
6. A política de substituição deve considerar o padrão de acesso MoE e o custo de reacessar páginas frias, não apenas LRU puro.
7. A aplicação mantém a propriedade do mmap e só faz munmap depois de liberar todas as importações correspondentes.

Esse pool pode funcionar como cache de mapeamentos de host, distinto do cache de especialistas GPU. A capacidade e a política ainda precisam ser determinadas por medição.

### 6. Nova ordem mínima de experimento

1. Confirmar a extensão e testar uma importação page-aligned pequena no sistema do usuário.
2. Medir separadamente tempo de zeMemAllocHost e zeMemFree, com sincronização explícita.
3. Repetir centenas/milhares de ciclos com a mesma região e com regiões diferentes; observar crescimento de RSS/PSS, handles/recursos e estabilidade.
4. Testar janelas de tamanhos crescentes e alinhamentos diferentes, sem sobreposição.
5. Manter uma janela importada viva e reutilizá-la para várias cópias/kernel launches, medindo o custo amortizado.
6. Testar duas ou mais janelas simultâneas, depois liberação/reutilização após conclusão dos eventos.
7. Só então testar um bloco de especialista real do GGUF customizado.

Conclusão provisória: a importação granular parece tecnicamente implementável, mas o modelo de desempenho correto não é importar/liberar a cada especialista/token. É um pool pequeno de janelas persistentes e reutilizáveis, sincronizadas com o trabalho assíncrono. O custo de import/free precisa ser medido localmente antes de definir a granularidade ou o tamanho do pool.


## Atualização — probe independente criado e cache USM não reutiliza External Memmap (2026-12-09)

### 1. Descoberta sobre o cache de alocações do runtime

O Intel Compute Runtime possui infraestrutura experimental para cache/reuso de alocações USM host, mas o código de `SVMAllocsManager::SvmAllocationCache` exclui explicitamente alocações marcadas como `isExternalMemmapAllocation`. Existe teste unitário com nome `givenAllocationsWhenInsertingAllocationThenDoNotInsertImportedInternalNorExternalMemmap`, que confirma `insert()` retornando false para External Memory Mapping.

Fonte: `shared/test/unit_test/memory_manager/unified_memory_manager_cache_tests.cpp`, no repositório intel/compute-runtime.

**Consequência:** não contar com o cache interno de host USM para amortizar `zeMemAllocHost`/`zeMemFree` de imports externos. O ArcAngel precisará manter um pool próprio de janelas importadas se o custo local de criação/liberação for significativo.

### 2. Probe independente adicionado ao fork

Criada a pasta `tests/level-zero-external-mmap/` na branch `investigation/low-memory-qwen4`, com:
- `main.cpp`: diagnóstico Level Zero, enumeração da extensão, arquivo temporário mmap, importação de duas janelas page-aligned não sobrepostas, verificação de identidade do ponteiro, cópia host-imported -> device -> host e verificação byte a byte, ciclos import/free, reutilização persistente e amostras de RSS/PSS/VmPin/page faults.
- `CMakeLists.txt`: build independente, linkando somente `ze_loader`.
- `README.md`: dependências, instruções e limitações do teste.

O programa é limitado por padrão a duas janelas de 4 MiB, 20 ciclos de import/free e 20 ciclos de reutilização. Limites máximos da CLI: 256 MiB por janela, 4 janelas, 1000 ciclos import/free e 10000 ciclos de reutilização. Usa arquivo temporário em `/tmp`, não usa `mlock`, não altera parâmetros do kernel/driver e não toca nos GGUFs do modelo.

### 3. Limites deliberados da primeira versão

- Valida importação e acesso pelo caminho de cópia GPU (command queue/copy), não ainda leitura por kernel SYCL.
- Inicializa os bytes do arquivo antes da importação; portanto não é benchmark de demand paging nem prova de RAM residente limitada.
- A extensão só será testada se o driver a anunciar por `zeDriverGetExtensionProperties`.
- Requer headers Level Zero com o descriptor External Memory Mapping (API 1.14+), CMake 3.20+ e compilador C++17. O ambiente do usuário tem runtime e compiler oneAPI funcionando, mas os headers não foram encontrados nos caminhos consultados; verificar o pacote de desenvolvimento antes de instalar.

### 4. Próxima sequência no sistema do usuário

1. Consultar `apt-cache policy libze-dev` e `apt-cache show libze-dev`; não instalar/atualizar o runtime Intel como parte desse passo.
2. Se o pacote candidato fornecer headers compatíveis com API 1.14+, instalar apenas o pacote de desenvolvimento.
3. Compilar o probe em `/tmp/l0-extmap-build`.
4. Executar defaults e guardar saída completa.
5. Se extensão ausente ou import rejeitado, parar e investigar versão/driver antes de alterar código.
6. Se passar, repetir com janelas 16/64 MiB e medir RSS/PSS/VmPin e latência.
7. Criar uma segunda fase de teste para leitura efetiva por kernel SYCL e teste de comportamento de páginas frias/demand paging.

**Status:** probe adicionado ao fork, mas ainda não compilado nem executado. Nenhuma alteração foi feita no loader, nos kernels ou no build principal do ArcAngel.
