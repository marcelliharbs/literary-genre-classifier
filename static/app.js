const statusEl = document.querySelector("#status");
const resultadosEl = document.querySelector("#resultados");
const avisosEl = document.querySelector("#avisos");
let estadoChat = null;

document.querySelectorAll("nav button").forEach(button => {
  button.addEventListener("click", () => {
    document.querySelectorAll("nav button").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".tab").forEach(t => t.classList.remove("active"));
    button.classList.add("active");
    document.querySelector("#" + button.dataset.tab).classList.add("active");
    if (button.dataset.tab === "avaliacao") carregarAvaliacoes();
  });
});

fetch("/api/status").then(r => r.json()).then(d => {
  statusEl.textContent = `${d.n_livros} livros · ${d.n_generos} grupos`;
}).catch(() => statusEl.textContent = "Servidor indisponível");

function renderItens(itens) {
  resultadosEl.innerHTML = itens.map(item => `
    <article class="card">
      <h3>${item.posicao}. ${item.titulo}</h3>
      ${item.autor ? `<p>${item.autor}</p>` : ""}
      ${item.genero ? `<p class="genero">${item.genero}</p>` : ""}
      <p>Similaridade: ${item.score}</p>
    </article>
  `).join("") || "<p>Nenhum resultado encontrado.</p>";
}

document.querySelector("#form-busca").addEventListener("submit", async event => {
  event.preventEvent?.();
  event.preventDefault();
  avisosEl.textContent = "Buscando...";
  const response = await fetch("/api/buscar", {
    method: "POST",
    headers: {"Content-Type":"application/json"},
    body: JSON.stringify({
      consulta: document.querySelector("#consulta").value,
      modelo: "hibrido",
      n: document.querySelector("#n").value
    })
  });
  const data = await response.json();
  if (!response.ok) {
    avisosEl.textContent = data.erro;
    return;
  }
  avisosEl.textContent = (data.avisos || []).join(" ");
  renderItens(data.itens);
});

function adicionarMensagem(tipo, texto) {
  const chat = document.querySelector("#chat-mensagens");
  const div = document.createElement("div");
  div.className = "mensagem " + tipo;
  div.textContent = texto;
  chat.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
}

document.querySelector("#form-gemini").addEventListener("submit", async event => {
  event.preventDefault();
  const input = document.querySelector("#gemini-chave");
  const status = document.querySelector("#gemini-status");
  status.textContent = "Ativando Gemini...";
  try {
    const response = await fetch("/api/configurar-gemini", {
      method: "POST",
      headers: {"Content-Type":"application/json"},
      body: JSON.stringify({chave: input.value})
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.erro || "Não foi possível ativar o Gemini.");
    input.value = "";
    status.textContent = data.mensagem;
  } catch (error) {
    status.textContent = error.message || "Não foi possível ativar o Gemini.";
  }
});

document.querySelector("#form-chat").addEventListener("submit", async event => {
  event.preventDefault();
  const input = document.querySelector("#mensagem");
  const mensagem = input.value.trim();
  if (!mensagem) return;
  adicionarMensagem("usuario", mensagem);
  input.value = "";
  const response = await fetch("/api/chat", {
    method:"POST",
    headers:{"Content-Type":"application/json"},
    body:JSON.stringify({mensagem, estado:estadoChat})
  });
  const data = await response.json();
  estadoChat = data.estado || estadoChat;
  adicionarMensagem("assistente", data.texto || data.erro);
});

let avaliacoesCarregadas = false;

function prepararCanvas(canvas) {
  const rect = canvas.getBoundingClientRect();
  const escala = window.devicePixelRatio || 1;
  canvas.width = Math.round(rect.width * escala);
  canvas.height = Math.round(rect.height * escala);
  const ctx = canvas.getContext("2d");
  ctx.scale(escala, escala);
  return { ctx, largura: rect.width, altura: rect.height };
}

function desenharBarrasAgrupadas(canvas, linhas, chaveA, chaveB, rotuloA, rotuloB) {
  const { ctx, largura, altura } = prepararCanvas(canvas);
  ctx.clearRect(0, 0, largura, altura);
  const margem = { esquerda: 52, direita: 18, topo: 36, inferior: 72 };
  const areaW = largura - margem.esquerda - margem.direita;
  const areaH = altura - margem.topo - margem.inferior;

  ctx.font = "12px sans-serif";
  ctx.textAlign = "right";
  ctx.fillStyle = "#667";
  for (let i = 0; i <= 5; i++) {
    const y = margem.topo + areaH - (i / 5) * areaH;
    ctx.beginPath();
    ctx.moveTo(margem.esquerda, y);
    ctx.lineTo(largura - margem.direita, y);
    ctx.strokeStyle = "#e7dfd1";
    ctx.stroke();
    ctx.fillText((i / 5).toFixed(1), margem.esquerda - 8, y + 4);
  }

  const grupo = areaW / linhas.length;
  const larguraBarra = Math.min(34, grupo * 0.34);
  linhas.forEach((linha, indice) => {
    const centro = margem.esquerda + grupo * indice + grupo / 2;
    const valorA = Number(linha[chaveA]);
    const valorB = Number(linha[chaveB]);
    const alturaA = valorA * areaH;
    const alturaB = valorB * areaH;

    ctx.fillStyle = "#397367";
    ctx.fillRect(centro - larguraBarra - 2, margem.topo + areaH - alturaA, larguraBarra, alturaA);
    ctx.fillStyle = "#c65d35";
    ctx.fillRect(centro + 2, margem.topo + areaH - alturaB, larguraBarra, alturaB);

    ctx.fillStyle = "#18324a";
    ctx.textAlign = "center";
    ctx.save();
    ctx.translate(centro, altura - margem.inferior + 16);
    ctx.rotate(-Math.PI / 5);
    ctx.fillText(linha.modelo, 0, 0);
    ctx.restore();
  });

  ctx.textAlign = "left";
  ctx.fillStyle = "#397367";
  ctx.fillRect(margem.esquerda, 12, 12, 12);
  ctx.fillStyle = "#18324a";
  ctx.fillText(rotuloA, margem.esquerda + 18, 22);
  ctx.fillStyle = "#c65d35";
  ctx.fillRect(margem.esquerda + 130, 12, 12, 12);
  ctx.fillStyle = "#18324a";
  ctx.fillText(rotuloB, margem.esquerda + 148, 22);
}

function desenharBarrasHorizontais(canvas, pares) {
  const { ctx, largura, altura } = prepararCanvas(canvas);
  ctx.clearRect(0, 0, largura, altura);
  const margem = { esquerda: 150, direita: 44, topo: 24, inferior: 24 };
  const areaW = largura - margem.esquerda - margem.direita;
  const areaH = altura - margem.topo - margem.inferior;
  const maximo = Math.max(...pares.map(par => par.valor), 1);
  const espaco = areaH / pares.length;

  ctx.font = "12px sans-serif";
  pares.forEach((par, indice) => {
    const y = margem.topo + indice * espaco + espaco * 0.28;
    ctx.textAlign = "right";
    ctx.fillStyle = "#18324a";
    ctx.fillText(par.nome, margem.esquerda - 10, y + 10);
    ctx.fillStyle = "#d9cfbd";
    ctx.fillRect(margem.esquerda, y, areaW, espaco * 0.48);
    ctx.fillStyle = "#397367";
    ctx.fillRect(margem.esquerda, y, areaW * (par.valor / maximo), espaco * 0.48);
    ctx.textAlign = "left";
    ctx.fillStyle = "#18324a";
    ctx.fillText(String(par.valor), margem.esquerda + areaW * (par.valor / maximo) + 6, y + 10);
  });
}

async function carregarAvaliacoes() {
  if (avaliacoesCarregadas) return;
  avaliacoesCarregadas = true;

  const response = await fetch("/api/resultados");
  if (!response.ok) return;
  const data = await response.json();

  const classificacao = data.classificacao_genero.linhas.map(linha => ({
    modelo: linha.modelo,
    acuracia: linha.acuracia,
    f1: linha.f1_macro
  }));
  desenharBarrasAgrupadas(
    document.querySelector("#grafico-classificacao"),
    classificacao,
    "acuracia",
    "f1",
    "Acurácia",
    "F1 macro"
  );

  const recomendacao = data.recomendacao_por_genero.linhas
    .filter(linha => linha.modelo !== "acaso (baseline)")
    .map(linha => ({
      modelo: linha.modelo.replace("tfidf+", "TF-IDF + ").replace("bow+", "BoW + ").replace("word2vec+", "Word2Vec + ").replace("bert", "BERT"),
      p5: linha["P@5"],
      mrr: linha.MRR
    }));
  desenharBarrasAgrupadas(
    document.querySelector("#grafico-recomendacao"),
    recomendacao,
    "p5",
    "mrr",
    "P@5",
    "MRR"
  );

  const generos = Object.entries(data.distribuicao_generos)
    .sort((a, b) => b[1] - a[1])
    .map(([nome, valor]) => ({ nome, valor }));
  desenharBarrasHorizontais(
    document.querySelector("#grafico-generos"),
    generos
  );

  document.querySelector("#tabela-avaliacao-manual").innerHTML = `
    <table>
      <thead>
        <tr>
          <th>Modelo</th>
          <th>Direta top-3</th>
          <th>Direta top-5</th>
          <th>Média top-3</th>
          <th>Média top-5</th>
        </tr>
      </thead>
      <tbody>
        ${data.avaliacao_manual.resumo.linhas.map(linha => `
          <tr>
            <td>${linha.modelo}</td>
            <td>${linha.direta_top3}</td>
            <td>${linha.direta_top5}</td>
            <td>${linha.media_top3.toFixed(2)}</td>
            <td>${linha.media_top5.toFixed(2)}</td>
          </tr>
        `).join("")}
      </tbody>
    </table>
  `;
}

const catalogoLivrosEl = document.querySelector("#catalogo-livros");
const catalogoTotalEl = document.querySelector("#catalogo-total");
const catalogoPaginacaoEl = document.querySelector("#catalogo-paginacao");

let paginaCatalogo = 1;
const livrosPorPagina = 12;

// Proteção para evitar que os dados do catálogo sejam
// interpretados como HTML.
function escaparHTML(valor) {
  return String(valor ?? "").replace(/[&<>"']/g, caractere => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#039;"
  })[caractere]);
}

// Carrega os gêneros disponíveis
function carregarGenerosCatalogo(generos) {
  const select = document.querySelector("#catalogo-genero");

  const selecionado = select.value;

  select.innerHTML = `
    <option value="">Todos os gêneros</option>
    ${generos.map(genero => `
      <option value="${escaparHTML(genero)}">
        ${escaparHTML(genero)}
      </option>
    `).join("")}
  `;

  select.value = selecionado;
}

// Consulta a API
async function carregarCatalogo(pagina = 1) {

  paginaCatalogo = pagina;

  catalogoLivrosEl.innerHTML = "<p>Carregando livros...</p>";

  const parametros = new URLSearchParams({
    busca: document.querySelector("#catalogo-busca").value,
    genero: document.querySelector("#catalogo-genero").value,
    ordenar: document.querySelector("#catalogo-ordenar").value,
    direcao: "asc",
    pagina: paginaCatalogo,
    por_pagina: livrosPorPagina
  });

  try {

    const response = await fetch(`/api/livros?${parametros}`);

    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.erro || "Erro ao carregar catálogo.");
    }

    carregarGenerosCatalogo(data.generos);

    catalogoTotalEl.textContent =
      `${data.total} livros encontrados`;

    renderizarCatalogo(data.livros);

    renderizarPaginacao(data);
    
  } catch (error) {

    catalogoLivrosEl.innerHTML =
      `<p>${escaparHTML(error.message)}</p>`;

    catalogoPaginacaoEl.innerHTML = "";
  }
}

// Renderiza os livros
function renderizarCatalogo(livros) {

  if (!livros.length) {
    catalogoLivrosEl.innerHTML =
      "<p>Nenhum livro encontrado.</p>";
    return;
  }

  catalogoLivrosEl.innerHTML = livros.map(livro => {

    const linkValido = /^https?:\/\//i.test(livro.link);

    return `
      <article class="card livro-card">

        <span class="livro-id">
          Gutenberg #${escaparHTML(livro.book_id)}
        </span>

        <h3>${escaparHTML(livro.titulo)}</h3>

        <p class="livro-autor">
          ${escaparHTML(livro.autor || "Autor desconhecido")}
        </p>

        <span class="genero">
          ${escaparHTML(livro.genero)}
        </span>

        <p class="livro-idioma">
          Idioma: ${escaparHTML(livro.idioma)}
        </p>

        <p class="livro-resumo">
          ${escaparHTML(livro.resumo || "Resumo indisponível.")}
        </p>

        <p class="livro-data">
          Disponibilizado em: ${escaparHTML(livro.data_publicacao)}
        </p>

        ${linkValido ? `
          <a
            href="${escaparHTML(livro.link)}"
            target="_blank"
            rel="noopener noreferrer"
            class="livro-link"
          >
            Acessar livro no Gutenberg →
          </a>
        ` : ""}

      </article>
    `;

  }).join("");
}

// Controles de paginação
function renderizarPaginacao(data) {

  const { pagina, total_paginas } = data;

  if (total_paginas <= 1) {
    catalogoPaginacaoEl.innerHTML = "";
    return;
  }

  catalogoPaginacaoEl.innerHTML = `
    <button
      ${pagina <= 1 ? "disabled" : ""}
      data-pagina="${pagina - 1}"
    >
      Anterior
    </button>

    <span>
      Página ${pagina} de ${total_paginas}
    </span>

    <button
      ${pagina >= total_paginas ? "disabled" : ""}
      data-pagina="${pagina + 1}"
    >
      Próxima
    </button>
  `;
}

// Pesquisa e filtros
document.querySelector("#form-catalogo")
  .addEventListener("submit", event => {

    event.preventDefault();
    carregarCatalogo(1);

  });

// Navegação entre páginas
catalogoPaginacaoEl.addEventListener("click", event => {

  const botao = event.target.closest("[data-pagina]");

  if (!botao || botao.disabled) return;

  carregarCatalogo(Number(botao.dataset.pagina));

});

// Carrega o catálogo ao acessar a aba
document.querySelector('[data-tab="catalogo"]')
  .addEventListener("click", () => {

    if (!catalogoLivrosEl.dataset.carregado) {
      carregarCatalogo(1);
      catalogoLivrosEl.dataset.carregado = "true";
    }

  });
